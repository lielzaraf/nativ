"""Analyze resident requests with Gemini and return structured results."""

from openai import OpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam
from pydantic import ValidationError

from nativ.llm import MODEL, get_client
from nativ.models import Request, RequestAnalysis

_GENERIC_ERROR_MESSAGE = "ניתוח הפנייה נכשל. נסו שוב מאוחר יותר."
_JUNCTION_WORDS = ("צומת", "פינת")

_DEVELOPER_INSTRUCTIONS = """נתח את פניית התושב והחזר את כל השדות לפי סכמת הפלט.

סוגי מפגעים (incident_type):
- lighting: חשמל ותאורה, כגון פנסי רחוב וחוטי חשמל.
- sanitation: תברואה וניקיון, כגון פינוי אשפה, פסולת וגרפיטי.
- roads: כבישים, מדרכות ותנועה, כגון בורות, מדרכות שבורות ורמזורים.
- water: מים, ביוב וניקוז, כגון נזילות, ביוב עולה, הצפות ומכסים.
- parks: גינון ועצים, כגון גינות ציבוריות, דשא ועצים.
- other: כל מה שלא מתאים לקטגוריות האחרות.
אם אי אפשר לזהות את סוג המפגע, החזר null והוסף incident_type ל-missing_fields.

רמות דחיפות (urgency):
- high: סכנה מיידית לבטיחות או לבריאות, כגון חוטי חשמל חשופים, עץ שחוסם כביש,
  ביוב עולה, בור פתוח או רמזור שאינו פועל.
- medium: פגיעה בבטיחות או באיכות החיים בלי סכנה מיידית, כגון פנס כבוי,
  מדרכה שבורה, אשפה שלא פונתה או נזילה.
- low: מטרד, כגון גרפיטי, דשא גבוה, פנס מהבהב או ספסל שבור.
קבע את הדחיפות לפי המפגע עצמו ולא לפי מילות התושב; למשל, "דחוף מאוד" על דשא
גבוה אינו מצדיק urgency גבוה. אם אי אפשר לקבוע דחיפות, החזר null. אם חסרים
פרטים (details ב-missing_fields), החזר urgency ו-urgency_reason כ-null.

שדות חסרים (missing_fields):
- address: אין כתובת מזוהה, הכוללת רחוב ומספר או צומת. שם רחוב בלי מספר, או
  תיאור כמו "ליד הקניון", אינו כתובת מזוהה.
- incident_type: אי אפשר לזהות את סוג המפגע.
- details: אין מספיק פרטים כדי להבין מה הבעיה.

אל תמציא כתובת: החזר רק כתובת או צומת שמופיעים במפורש בפנייה, ואחרת החזר
address כ-null והוסף address ל-missing_fields. אם יש כמה מפגעים, התמקד בחמור
או המרכזי שבהם. כתוב את address ואת summary תמיד בעברית, גם כשהפנייה בשפה
אחרת (למשל Ben Yehuda 5 נכתב "בן יהודה 5"). אל תוסיף שדות שאינם בסכמה.

הפנייה עשויה לכלול כמה הודעות של התושב, מהישנה לחדשה. אם בהודעה מאוחרת
התושב מתקן או מחליף פרט, למשל כתובת, השתמש תמיד בערך מההודעה האחרונה."""
_FEW_SHOT_MESSAGES: list[ChatCompletionMessageParam] = [
    {
        "role": "user",
        "content": "פנס הרחוב ברחוב החרוב 7 לא עובד כבר מאתמול.",
    },
    {
        "role": "assistant",
        "content": (
            '{"address":"רחוב החרוב 7","incident_type":"lighting",'
            '"summary":"פנס הרחוב ברחוב החרוב 7 אינו פועל.",'
            '"urgency":"medium",'
            '"urgency_reason":"פנס רחוב כבוי פוגע באיכות החיים אך אינו מתואר '
            'כסכנה מיידית.","missing_fields":[]}'
        ),
    },
    {
        "role": "user",
        "content": "בצומת הרחובות התמר והגפן יש בור פתוח בכביש.",
    },
    {
        "role": "assistant",
        "content": (
            '{"address":"צומת הרחובות התמר והגפן","incident_type":"roads",'
            '"summary":"בור פתוח בכביש בצומת הרחובות התמר והגפן.",'
            '"urgency":"high",'
            '"urgency_reason":"בור פתוח בכביש מהווה סכנה מיידית לבטיחות.",'
            '"missing_fields":[]}'
        ),
    },
    {
        "role": "user",
        "content": "דחוף מאוד, תטפלו בזה!",
    },
    {
        "role": "assistant",
        "content": (
            '{"address":null,"incident_type":null,'
            '"summary":"לא נמסרו פרטים שמאפשרים לזהות את המפגע.",'
            '"urgency":null,"urgency_reason":null,'
            '"missing_fields":["address","incident_type","details"]}'
        ),
    },
]


class AnalysisError(Exception):
    """Raised when a request cannot be analyzed."""


def _get_client() -> OpenAI:
    try:
        return get_client()
    except OpenAIError:
        raise AnalysisError(_GENERIC_ERROR_MESSAGE) from None


def analyze_request(request: Request) -> RequestAnalysis:
    """Analyze a resident request and return its structured result."""
    if not request.text.strip():
        return RequestAnalysis(
            address=None,
            incident_type=None,
            summary=None,
            urgency=None,
            urgency_reason=None,
            missing_fields=["address", "incident_type", "details"],
        )

    messages: list[ChatCompletionMessageParam] = [
        {"role": "developer", "content": _DEVELOPER_INSTRUCTIONS},
        *_FEW_SHOT_MESSAGES,
        {"role": "user", "content": request.text},
    ]

    try:
        completion = _get_client().chat.completions.parse(
            model=MODEL,
            messages=messages,
            response_format=RequestAnalysis,
            temperature=0,
        )
    except (OpenAIError, ValidationError, ValueError):
        raise AnalysisError(_GENERIC_ERROR_MESSAGE) from None

    if not completion.choices:
        raise AnalysisError(_GENERIC_ERROR_MESSAGE)

    result = completion.choices[0].message.parsed
    if result is None:
        raise AnalysisError(_GENERIC_ERROR_MESSAGE)

    return _enforce_consistency(result)


def _is_specific_address(address: str) -> bool:
    """Return True if the address has a house number or names a junction."""
    has_number = any(char.isdigit() for char in address)
    return has_number or any(word in address for word in _JUNCTION_WORDS)


def _enforce_consistency(result: RequestAnalysis) -> RequestAnalysis:
    """Apply the evaluation rules in regular code after the LLM answers."""
    updates: dict[str, object] = {}
    missing_fields = list(result.missing_fields)

    address = result.address
    if address is not None and not _is_specific_address(address):
        address = None
        updates["address"] = None
    if address is None and "address" not in missing_fields:
        missing_fields.append("address")
    if result.incident_type is None and "incident_type" not in missing_fields:
        missing_fields.append("incident_type")

    if "details" in missing_fields and result.urgency is not None:
        updates["urgency"] = None
        updates["urgency_reason"] = None

    if missing_fields != result.missing_fields:
        updates["missing_fields"] = missing_fields

    return result.model_copy(update=updates) if updates else result
