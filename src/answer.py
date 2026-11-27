"""Extractive answer stage over search B: pick one cited line or answer "근거를 찾을 수 없습니다"."""

import argparse
import re
import sys
from pathlib import Path

from cli_output import emit_json, emit_text
from hybrid_search import hybrid_search, load_encoder, open_readonly
from lexical_search import index_status, require_index
from search_errors import SearchFailure, new_trace_id

NO_EVIDENCE = "근거를 찾을 수 없습니다"
FEATURE = "F-C02 answer-question"

ARTICLE_IN_QUESTION = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
ARTICLE_AT_LINE_START = re.compile(r"^\s*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
DEADLINE_QUESTION = re.compile(r"며칠|언제|몇\s*(?:일|년|개월|시간)|얼마\s*(?:동안|나\s*오래)")
# Deadline kinds: 'strict' asks for a period/deadline (the line must state one); 'event' asks plain 언제
# (a triggering event such as '퇴직하는 경우' answers it as well as a period does).
DEADLINE_STRICT = re.compile(r"며칠|언제\s*까지|몇\s*(?:영업일|일|년|개월|시간|주|달)|얼마\s*(?:동안|나\s*오래|만에|이내)"
                             r"|(?:기한|시한|마감일?)(?:은|는|이|가)?\s*(?:언제|며칠|얼마|몇|있|정해|되나|인가|입니까|[?？]|$)")
DEADLINE_EVENT = re.compile(r"언제(?!\s*까지|든|나)")
DURATION = re.compile(r"\d+\s*(?:영업일|일|개월|년|시간|주|분|달)|일주일|열흘|보름|하루|이틀|사흘|나흘|닷새"
                      r"|한\s*달|두\s*달|즉시|지체\s*없이|당일")
EVENT_TIME = re.compile(DURATION.pattern + r"|(?<![가-힣])(?:때|시)(?:에|에는|부터|까지)?(?![가-힣])|경우|직후|직전"
                        r"|이전|이후|전에|후에|까지|마다|매(?:년|월|주|일|분기)|\d+\s*월"
                        r"|(?:하|되|나|치|오|지|기|으)면(?![가-힣])"
                        r"|(?<![가-힣])(?:후|뒤)(?:에|에는|부터)?(?![가-힣])")
TRAILING_WORDS = {"하나요", "되나요", "있나요", "없나요", "할까요", "될까요", "합니까", "됩니까",
                  "인가요", "수", "어떻게", "언제", "언제까지", "며칠", "누가", "누구", "무엇",
                  "무엇을", "왜", "몇", "얼마나"}
SUFFIXES = sorted(["해야", "하나요", "되나요", "해도", "하려면", "하면", "할", "한", "된", "되는",
                   "하는", "으면", "면", "나요", "을", "를", "은", "는", "이", "가", "에", "로", "으로"],
                  key=len, reverse=True)
HEADER = re.compile(r"^\s*(?:제\s*\d+\s*조(?:\s*의\s*\d+)?(?:\([^)]*\))?|답변\s*:)\s*")

# Structure (F-C03): article header with optional title, circled paragraph marks, item marks.
ARTICLE_HEAD = re.compile(r"^\s*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?(?:\(([^)]*)\))?\s*")
CIRCLED = {chr(0x2460 + i): i + 1 for i in range(20)}  # ①..⑳
ITEM_HEAD = re.compile(r"^\s*(\d+|[가-하])\.\s")

# Focus word (F-C01 v2). Light predicates / frame nouns carry no checkable content.
COVERAGE_MIN = 0.5
WH_WORD = re.compile(r"^(?:무엇|무슨|어디|언제|누구|며칠|얼마|어떤|어느|몇|어떻게|왜)\w*$")
_ENDING = (r"(?:나요|가요|한가요|인가요|하나요|합니까|습니까|어야|아야|여야|야|어|아|여|으면|면|는|은|을|지|기|게|고|요)?")
LIGHT_PREDICATE = re.compile(r"^(?:생기|생겨|생겼|생긴|생길|되|돼|된|될|있|없|주|줘|준|줄|주어|받|하|해|한|할|보|봐|본|볼"
                             r"|않|않으|필요|필요한|가능|가능한|정하|정한)" + _ENDING + "$")
# '기한' etc. are frames: the deadline check (not the word) carries them.
# '사람', '주체' ('허락하는 사람은 누구') frame the actor asked for; the line names the actor itself.
FRAME_NOUNS = {"조건", "요건", "절차", "방법", "내용", "기준", "대상", "범위", "경우", "기한", "시한", "마감", "마감일",
               "사람", "주체"}
# Aspect nouns ('모양') are rarely repeated verbatim by the answer line: they switch to coverage mode but
# stay content terms (matched through their paraphrase set).
ASPECT_NOUNS = {"모양", "형태", "모습", "생김새", "형상", "색", "색깔", "색상", "빛깔"}
# '원칙적으로' marks that the general rule (not an exception) is asked; it is not content the line repeats.
STOP_WORDS = {"수", "것", "때", "더", "등", "그", "따르면", "따른", "규정", "최소", "최대", "평균", "하면", "동안",
              "안에", "지", "한", "이내", "이내에", "이내로", "내에", "내로", "후에", "전에", "만에", "안으로",
              "원칙적", "원칙적으로", "원칙상"}
PRINCIPLE_QUESTION = re.compile(r"원칙적|원칙상")
EXCEPTION_LEAD = re.compile(r"^\s*[①-⑳]?\s*(?:\d+\.\s*)?(?:다만|단\s*,|단\s)")

# Value aspects (color / shape). '무슨 색이고 무슨 모양인가요' asks for concrete values: the line must state an
# actual color (and, when also asked, an actual shape). A generic mention ('정해진 색과 모양') is not evidence.
_ASPECT_TAIL = r"(?:이고|이며|이나|이랑|랑|은|는|이|을|를|과|와|도|인가요|인지요|인지|입니까|이에요|예요|이요|으로|로)?"
COLOR_NOUN = re.compile(rf"^(?:색|색깔|색상|빛깔){_ASPECT_TAIL}$")
SHAPE_NOUN = re.compile(rf"^(?:모양|형태|모습|생김새|형상){_ASPECT_TAIL}$")
ASK_DETERMINERS = {"무슨", "어떤", "어느", "어떠한"}
COLOR_VALUE = re.compile(r"빨간|빨강|붉은|파란|파랑|푸른|노란|노랑|초록|연두|녹색|검은|검정|까만|하얀|(?<![가-힣])흰"
                         r"|회색|주황|보라색|보랏빛|분홍|남색|하늘색|갈색|금색|은색|적색|청색|황색|백색|흑색|자주색")
SHAPE_VALUE = re.compile(r"동그라미|동그란|둥근|원형|타원|세모|삼각|네모|사각|마름모|오각|육각|팔각|별표|하트|화살표"
                         r"|십자|가위표|(?<![가-힣])원(?=\s*(?:모양|안|으로|을|이|에|과|와|[,.)]|$))"
                         r"|(?<![가-힣])별(?=\s*(?:모양|로|을|이|[,.)]|$))|[○●◯△▲▽▼□■◇◆☆★♡♥×]")

# Event completion: '점검을 끝내면' matches a line stating the time after completion ('점검 종료 후',
# '마치면', '끝난 뒤'); a line on the time before it ('종료 전') or during it does not.
COMPLETION_QUESTION = re.compile(r"^(?:끝내|끝나|끝마치|마치)[가-힣]*면$")
COMPLETION_AFTER = re.compile(r"(?:종료|완료|끝마치|끝마친|마치|마친|마쳤|끝나|끝난|끝났|끝내|끝낸|끝냈)"
                              r"(?:하고\s*나|되고\s*나|고\s*나|하였을|되었을|했을|됐을|하는|되는|하|되|된|한|할|될)?\s*"
                              r"(?:후|뒤|이후|다음|직후|즉시|시(?![가-힣])|때|대로|면)")
# Completion mentioned without asking its timing ('보존기간이 끝나면 폐기하나요?'): any completion phrase
# ('끝나도', '종료된') carries the term; the order filter applies only to timing questions (언제/며칠).
COMPLETION_ANY = re.compile(r"종료|완료|끝마치|끝마친|마치|마친|마쳤|끝나|끝난|끝났|끝내|끝낸|끝냈")
# '문을 열다' is the plain form of '개방'.
DOOR_WORDS = {"문", "문을", "문이", "문은"}
OPEN_VERB = re.compile(r"^(?:열(?:[어고면리린릴려기지까도수]|$)|엽|여나|여는|연다)")
COPULA_END = re.compile(r"(?:인가요|인지요|인지|입니까|이에요|예요|이나요|인데요)$")
# Counted lists ('두 가지', '세 종류') ask for several items; the counter is not content.
NUMERAL = re.compile(r"^(?:\d+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|여러|몇)$")
COUNTER = re.compile(r"^(?:가지|종류)(?:가|를|는|은|의|로|이|에|만)?$")
COMPOUND_COUNT = re.compile(r"^(?:\d+|한|두|세|네|다섯|여러|몇)가지(?:가|를|는|은|의|로|이|에|만)?$")
PARTICLES = sorted(["에서는", "으로는", "에게는", "에서", "에게", "으로", "부터", "까지", "이나", "이면", "에는",
                    "은", "는", "이", "가", "을", "를", "에", "로", "의", "도", "만", "과", "와"],
                   key=len, reverse=True)

# Paraphrase (F-C01 v3): conservative only. A question term also matches its Sino-Korean stem
# ('환불하려면' -> '환불'), its space-free form, or a member of a small synonym set. Never broader.
VERB_ENDINGS = sorted(["하려면", "해야", "해서", "하면", "하는", "하나요", "합니까", "하고", "하여", "했을", "했던",
                       "할", "한", "되려면", "되면", "되는", "되나요", "되어야", "되어", "됩니까", "된", "될",
                       "돼야", "받으려면", "받으면", "받을", "받는", "받나요", "받아야", "받은",
                       "인가요", "인지", "입니까", "이에요", "예요", "인데", "이라면",
                       "해줘야", "해주나요", "해주는", "해줘", "해"],
                      key=len, reverse=True)
NO_STEM = {"최소한", "최대한", "무제한", "이상한"}
# Open-syllable verb stems whose endings fuse into the last syllable ('남기' -> '남긴', '남길', '남깁').
FUSING_VERB_STEMS = {"남기"}
SYNONYMS = ({"환불", "환급"}, {"해지", "해약"}, {"보관", "보존"})
# Verb paraphrases: a question form (prefix) -> evidence substrings that state the same act.
PARAPHRASES = (
    (re.compile(r"^(?:돌려(?:줘|주|줄|준|줍|드|보내)?|반납|반환)"), {"반납", "반환", "돌려주", "돌려줘", "돌려드", "돌려보내"}),
    (re.compile(r"^(?:알려|알리|알릴|알린|알렸|통보|통지)"), {"통보", "통지", "알려", "알리", "고지",
                                                         "보고하", "보고한", "보고해", "보고되"}),
    (re.compile(r"^(?:기다리|기다려|기다린|기다릴|대기)"), {"기다리", "기다려", "기다린", "기다릴", "대기", "때까지"}),
    (re.compile(r"^(?:젖|축축|물기)"), {"젖", "축축", "물기", "습기"}),
    (re.compile(r"^(?:허락|허가|승인)"), {"허락", "허가", "승인"}),
    (re.compile(r"^(?:바꾸|바꿔|바꿀|바꾼|바꿨|바꿈|교환|교체)"), {"교환", "교체", "바꾸", "바꿔", "바꿀", "바꾼", "바꿨"}),
    (re.compile(r"^(?:모양|형태|모습|생김새|형상)"), {"모양", "형태", "모습", "생김새", "형상"}),
    (re.compile(r"^(?:회수|거둬|거두)"), {"회수", "거둬", "거두"}),
    (re.compile(r"^개방"), {"개방", "문을열", "문을엽", "문을연", "문을여", "문열"}),
)

# Material conditions (F-C04): when the question carries one, the cited line (or its article title)
# must carry it too. Question triggers are narrow on purpose; evidence patterns allow legal phrasing.
CONDITIONS = (
    ("absence", r"부재|자리에\s*없|자리를\s*비|공석|궐위|출장\s*중|휴가\s*중",
     r"부재|공석|궐위|자리를\s*비|출장|휴가|직무를\s*수행할\s*수\s*없|사고\s*(?:등으로|로)"),
    ("delegation", r"위임|대리(?!점)|대신|대행|대결",
     r"위임|대리(?!점)|대신|대행|대결|직무를\s*대"),
    ("loss", r"분실|잃어버|잃었|도난|망실", r"분실|잃어버|도난|망실"),
    ("damage", r"훼손|파손|손상|망가|깨지|깨졌|찢어|고장", r"훼손|파손|손상|고장|오손|망가"),
    # Incident kind: a response rule is bound to its incident. Shared response verbs ('알려야' ~ '통보한다')
    # must not carry a fire question onto a leak-response line, or the reverse.
    ("incident_fire", r"화재|불이\s*(?:나|났|난|붙)|불나|불난|불났|불붙",
     r"화재|불이\s*(?:나|났|난|붙)|불나|불난|불났|불붙"),
    ("incident_leak", r"유출|누출|누설", r"유출|누출|누설"),
    # Restricted object status: a forged/counterfeit object is not the ordinary object of the same name.
    ("status_forged", r"위조|변조|가짜|모조(?!리)", r"위조|변조|가짜|모조(?!리)"),
    ("refusal", r"거절|거부|반려|불허|불승인",
     r"거절|거부|반려|불허|불승인|승인하지\s*(?:않|아니)|수리하지\s*(?:않|아니)|받아들이지\s*(?:않|아니)"),
    ("exception", r"예외|제외되|제외\s*대상|적용\s*제외|적용되지\s*않|단서",
     r"예외|제외|다만|그러하지\s*아니|적용하지\s*(?:않|아니)|적용되지\s*(?:않|아니)"),
    ("medium_written", r"서면|종이|(?<!전자)우편|문서로|등기", r"서면|(?<!전자)우편|문서로|등기|종이"),
    ("medium_electronic", r"이메일|[eE]-?mail|전자\s*(?:우편|메일|문서|서명|결재|방식|신청|제출|적)|온라인|인터넷"
                          r"|웹사이트|홈페이지|메일",
     r"이메일|[eE]-?mail|전자|온라인|인터넷|웹사이트|홈페이지|메일|정보통신망|전산|시스템"),
    ("medium_phone", r"전화(?!\s*번호)|유선|콜센터", r"전화|유선|콜센터"),
    ("medium_fax", r"팩스|팩시밀리|[fF][aA][xX]", r"팩스|팩시밀리|[fF][aA][xX]"),
    ("medium_visit", r"방문|대면|창구|직접\s*(?:가서|찾아|제출)", r"방문|대면|창구|직접\s*(?:제출|출석|방문)|출석"),
    ("medium_sms", r"문자\s*(?:로|메시지)|SMS|sms|카카오톡|알림톡", r"문자|SMS|sms|카카오톡|알림톡"),
)
CONDITION_QUESTION = {name: re.compile(q) for name, q, _ in CONDITIONS}
CONDITION_EVIDENCE = {name: re.compile(e) for name, _, e in CONDITIONS}
# '소송 서면', '준비서면' name a court filing (the document something goes into), not the written medium.
FILING_NAME = re.compile(r"(?:소송|준비|답변|항소|상고|재판)\s*서면")
# A status label ('대체됨', quoted '대체된') marks a superseded document; it is not an alternative scenario.
STATUS_LABEL = re.compile(r"[\"'“”‘’「」『』]\s*대체(?:됨|된)\s*[\"'“”‘’「」『』]|대체됨")

# Alternative (F-C04): 'X를 할 수 없는 경우 / 불가능하면 어떻게' asks for the fallback rule. A line stating
# only the normal rule is not evidence: the line must itself carry the inability condition, or an
# inability together with an explicit alternative.
_UNABLE = r"(?:수\s*없|불가능|곤란|어렵|어려|못\s*[하한할해했])"
INABILITY = re.compile(_UNABLE)
INABILITY_COND = re.compile(rf"{_UNABLE}[가-힣]*\s*(?:경우|때)|{_UNABLE}[가-힣]*면(?![가-힣])")
ALT_QUESTION = re.compile(r"대체\s*(?:방법|수단|절차)|대안|다른\s*(?:방법|수단)|갈음")
ALT_EVIDENCE = re.compile(r"갈음|대신|대체\s*(?:방법|수단)|대체할\s*수|대체하여|대안|별도의|다른\s*(?:방법|수단)")

# Absence binding: the absence must hold for the same actor(s). Actors are the nouns of the clause right
# before the absence word ('팀장이 부재', '부팀장도 자리에 없'); '도', '모두' or several actors mean a joint
# absence, which is a different condition from a single one.
ABSENCE_BREAK = re.compile(r"[,.;:!?·()\[\]（）【】\"']|(?:하고|이고|되고|하며|이며|으며|하여|면서|거나|지만|는데|[가-힣]면)(?=\s)")
ADDITIVE_WORDS = {"모두", "함께", "동시에", "전부", "둘", "다", "모두가", "둘다"}
ADDITIVE_PARTICLES = {"도", "마저", "조차", "까지"}
ACTOR_PARTICLES = sorted(["께서는", "께서", "이나", "마저", "조차", "까지", "은", "는", "이", "가", "도", "과", "와", "의", "님"],
                         key=len, reverse=True)
ACTOR_STOP = {"출장", "휴가", "사고", "질병", "기타", "사유", "부득이한", "일시적으로", "장기간", "또는", "혹은", "그리고",
              "이미", "아직", "만약", "만일", "혹시", "갑자기", "직무", "자리", "사정", "경우", "동안", "해당", "같은",
              "모든", "다른", "등", "및"}
ACTOR_BAD_END = re.compile(r"(?:으로|로|에|에서|하여|해서|인해|하고|되어|하는|있는|없는|중|된|한|할|면|고|서|게|며)$")
# Substitution: '관장이 부재하면 누가 대신 승인하나요' asks who acts for the absent actor. Only this phrase
# (never 위임/대리/대행/대결) may be answered by a line naming another actor as the doer of the asked act.
SUBSTITUTE_QUESTION = re.compile(r"누가\s*대신|대신\s*누가")
SUBJECT_PARTICLES = {"께서는", "께서", "은", "는", "이", "가"}

# Modifier binding: '임시 출입증' vs a line about '전자 출입증' is a different object.
MODIFIER_STOP = {"해당", "모든", "기존", "일반", "기타", "같은", "다른", "이미", "아직", "다시", "바로", "반드시", "먼저",
                 "함께", "직접", "모두", "또는", "혹은", "그리고", "만약", "만일", "혹시", "이번", "다음", "지난", "현재",
                 "지금", "처음", "최초", "항상", "언제나", "보통", "주로", "따로", "별도", "중인", "관련", "관한", "대한",
                 "위한", "각각", "전체", "일부", "어느", "이런", "그런", "저런", "아무", "정말", "계속", "새로",
                 # conjunctive adverbs of legal text ('② 다만 바닥에') never name an object kind
                 "다만", "또한", "그러나", "따라서", "이때", "특히", "단지", "오직"}
ADNOMINAL_END = re.compile(r"(?:는|은|한|된|할|될|던|든|을|난|린|른|온|운|면|고|며|서|게|요|야|여|어|해|돼|함|됨|다|려)$")

# Editions (F-C04). Trusted sources only: explicit `edition` metadata or the document's own leading
# header rows. The snapshot `version` is a content hash and is never used for ordering.
YEAR = r"(?:19|20)\d{2}"
Q_EDITION_YEAR = re.compile(rf"(?<!\d)({YEAR})\s*년?\s*(?:도\s*)?(?:개정판|개정본|구판|신판|현행판|최신판|개정|판|기준"
                            rf"|시행|적용|버전|규정|약관|지침|규칙|매뉴얼|본)")
Q_CURRENT = re.compile(r"현행|최신\s*(?:판|버전|규정|약관|기준|본)|현재\s*(?:기준|규정|약관|버전|판|시행|적용)"
                       r"|개정\s*(?:후|된\s*(?:규정|약관))|지금\s*(?:기준|규정|약관|적용)")
_OLD_EDITION = r"(?:(?<![가-힣])|(?<=년)|(?<=도))구판"
Q_OLD = re.compile(_OLD_EDITION + r"|(?<![가-힣])구\s*(?:버전|규정|약관)|종전|개정\s*전"
                   r"|(?:이전|예전|과거|옛|지난)\s*(?:판|버전|규정|약관|기준|본)")
# An old edition named (without a year) as the thing acted on ('예전 판은 삭제되나요', '옛 판을 인용해도')
# is the topic of a document-handling rule, not the source edition the answer must come from. An adjacent
# '개정 후' is then the time of that act, not the post-revision edition.
OLD_EDITION_OBJECT = re.compile(
    r"(?:개정\s*(?:이\s*)?후(?:에는|에도|에)?\s*)?(?<![가-힣])"
    r"(?:구판|구\s*(?:판|버전|규정|약관)|종전\s*(?:판|버전|규정|약관|본)?|개정\s*전\s*(?:판|버전|규정|약관|본)"
    r"|(?:이전|예전|과거|옛|지난)\s*(?:판|버전|규정|약관|본))(?:은|는|이|가|을|를|도)(?![가-힣])")
EDITION_ACTION = re.compile(r"^(?:삭제|폐기|파기|인용|보존|보관|열람|게시|배포|공개|회수|참조|참고|사용|복사|출력"
                            r"|인쇄|첨부)")
EDITION_WORD = re.compile(rf"^(?:{YEAR}\D*|현행|최신\w*|구판|종전|현재|지금|예전|과거|이전|옛|지난|구|판|버전)$")
HEADER_MAX_ROWS = 3
_DATE = rf"({YEAR})\s*[.\-/년]\s*\d{{1,2}}\s*[.\-/월]\s*\d{{1,2}}\s*[.일]?"
H_EFFECTIVE = re.compile(rf"시행\s*(?:일|일자)?\s*[:：]?\s*({YEAR})|{_DATE}\s*\)?\s*(?:부터\s*)?시행"
                         rf"|(?<![\d.])({YEAR})\s*년\s*(?:도\s*)?(?:부터\s*)?시행"
                         rf"|{_DATE}\s*\)?\s*(?:부터\s*)?적용|(?<![\d.])({YEAR})\s*년\s*(?:도\s*)?(?:부터\s*)?적용")
_ED_SUFFIX = r"(?:개정판|개정본|구판|신판|현행판|최신판|판|버전|본|기준)"
H_EDITION = re.compile(rf"({YEAR})\s*년?\s*(?:도\s*)?{_ED_SUFFIX}(?![가-힣])"
                       rf"|(?:버전|[vV]ersion|[vV]er\.?)\s*[:：]?\s*({YEAR})")
H_REVISED = re.compile(rf"개정\s*(?:일|일자)?\s*[:：]?\s*({YEAR})|{_DATE}\s*,?\s*(?:일부|전부)?\s*개정"
                       rf"|(?<![\d.])({YEAR})\s*년?\s*(?:도\s*)?(?:일부|전부)?\s*개정(?![판본])")
H_CURRENT = re.compile(r"현행|시행\s*중|최신판")
H_OLD = re.compile(r"폐지|" + _OLD_EDITION + r"|종전|개정\s*전|효력\s*상실|실효(?!성)"
                   r"|(?<![가-힣])구\s*(?:규정|약관|버전|판)|[(\[]\s*구\s*[)\]]")
# Typical title rows: '제목: X (2023년 구판)', '# X [2024]', '2024년 X 지침', 'X 2024'.
H_TITLE_LABEL = re.compile(r"^\s*[#>*\-\s]*(?:[\[【<]\s*(?:문서\s*제목|제목|문서명|표제|명칭|[Tt]itle)\s*[\]】>]\s*[:：]?"
                           r"|(?:문서\s*제목|제목|문서명|표제|명칭|[Tt]itle)\s*[:：])\s*")
H_TITLE_LEADING = re.compile(rf"^[\s#>*\-]*({YEAR})\s*년\s*(?:도\s*)?(?=[가-힣])")
H_TITLE_TRAILING = re.compile(rf"(?<![\d.\-/:~])({YEAR})\s*(?:년\s*(?:도)?)?\s*$")
H_BRACKET = re.compile(r"[\[(（【〔]([^\[\]()（）【】〔〕]*)[\])）】〕]")
BRACKET_EDITION_TOKENS = {"구판", "신판", "현행", "현행판", "최신", "최신판", "개정판", "개정본", "판", "버전", "본", "기준",
                          "구", "신"}
HEADER_LABEL = re.compile(r"^\s*(?:답변|질문|문의|[QA])\s*[:.)]")
SENTENCE_END = re.compile(r"(?:다|요|니다|까)\s*[.!]?\s*$")
EDITION_MARK = re.compile(rf"{YEAR}|시행|개정|현행|폐지|구판|종전|버전|[vV]er|^[(\[]\s*구\s*[)\]]$")
STATUS_ALIASES = {"current": "current", "현행": "current", "active": "current",
                  "old": "old", "superseded": "old", "repealed": "old", "구판": "old", "폐지": "old", "종전": "old"}


def _article_key(match):
    return match.group(1) + (f"의{match.group(2)}" if match.group(2) else "")


# @feature F-C01 answer-evidence-select
def articles_asked(question):
    """'제3조' -> ['3'], '제3조의2' -> ['3의2'], '제13조' -> ['13']. Compared to line articles as whole keys."""
    return sorted({_article_key(m) for m in ARTICLE_IN_QUESTION.finditer(question)})


# @feature F-C01 answer-evidence-select
def line_article(text):
    match = ARTICLE_AT_LINE_START.match(text)
    return _article_key(match) if match else None


def _question_words(question):
    """Words without punctuation, article/paragraph references ('제60조에서', '제2항의') and list counters
    ('두 가지', '세가지는', '몇 종류')."""
    words = [w for w in re.sub(r"[^\w\s]", " ", question).split() if not re.match(r"^제\d+(?:조|항)", w)]
    out, skip = [], False
    for i, word in enumerate(words):
        if skip:
            skip = False
            continue
        if COMPOUND_COUNT.match(word):
            continue
        if NUMERAL.match(word) and i + 1 < len(words) and COUNTER.match(words[i + 1]):
            skip = True
            continue
        out.append(word)
    return out


def _strip_particle(word):
    for particle in PARTICLES:
        if word.endswith(particle) and len(word) - len(particle) >= 2:
            return word[:-len(particle)]
    return word


def _noun_stem(word):
    """Particle and copula removed: '기한은' -> '기한', '모양인가요' -> '모양'."""
    stem = _strip_particle(word)
    m = COPULA_END.search(stem)
    if m and m.start() >= 2:
        stem = stem[:m.start()]
    return stem


# @feature F-C01 answer-evidence-select
def question_focus(question):
    """-> (focus stem, mode). mode 'exact': the stem must appear in the line.
    mode 'coverage': the last content word is a light predicate / frame noun / 1-char stem (or absent),
    so evidence is judged by question content-term coverage instead (never skipped)."""
    words, light = _question_words(question), False
    while words:
        word = words[-1]
        if len(words) >= 2 and words[-2] == "몇":  # counter after 몇: '몇 분인가요', '몇 회'
            words.pop()
        elif word in TRAILING_WORDS or WH_WORD.match(word) or word in STOP_WORDS:
            words.pop()
        elif (LIGHT_PREDICATE.match(word) or _noun_stem(word) in FRAME_NOUNS or _noun_stem(word) in ASPECT_NOUNS
              or COLOR_NOUN.match(word) or SHAPE_NOUN.match(word)):
            light = True
            words.pop()
        else:
            break
    if light or not words:
        return None, "coverage"
    word = words[-1]
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) > len(suffix):
            word = word[:-len(suffix)]
            break
    return (word, "exact") if len(word) >= 2 else (None, "coverage")


# @feature F-C01 answer-evidence-select
def question_predicate(question):
    """Focus stem when it must appear verbatim, else None (kept for callers of v1)."""
    return question_focus(question)[0]


def _aspect_words(words):
    """{index: "color"|"shape"} for value-aspect nouns asked with a determiner ('무슨 색이고', '어떤 모양'),
    a trailing wh word ('색은 무엇') or conjoined to such a noun ('무슨 색과 모양'). Only active when a
    color is asked: a shape-only question keeps its usual term matching."""
    found = {}
    for _ in range(2):  # second pass picks up nouns conjoined to an aspect found later in the question
        for i, word in enumerate(words):
            if i in found:
                continue
            kind = "color" if COLOR_NOUN.match(word) else "shape" if SHAPE_NOUN.match(word) else None
            if kind is None:
                continue
            prev = words[i - 1] if i else ""
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if (prev in ASK_DETERMINERS or (bool(WH_WORD.match(nxt)) and nxt not in ASK_DETERMINERS)
                    or (i - 1) in found or (i + 1) in found):
                found[i] = kind
    return found if "color" in found.values() else {}


# @feature F-C01 answer-evidence-select
def aspect_request(question):
    """Value aspects the question asks for: [], ["color"] or ["color", "shape"]."""
    kinds = set(_aspect_words(_question_words(question)).values())
    return [k for k in ("color", "shape") if k in kinds]


# @feature F-C01 answer-evidence-select
def aspect_present(kind, text):
    """The line states a concrete value: an actual color name / an actual shape, not just '색', '모양'."""
    return bool((COLOR_VALUE if kind == "color" else SHAPE_VALUE).search(text))


# @feature F-C01 answer-evidence-select
def question_terms(question):
    """Content terms for coverage: particles removed, >= 2 chars, no wh/light/frame/stop words."""
    terms = []
    words = _question_words(question)
    aspect_at = _aspect_words(words)  # value aspects are checked by aspect_present, not as words
    skip = set(aspect_at)
    for i, word in enumerate(words):
        if i in skip:
            continue
        if word in DOOR_WORDS and i + 1 < len(words) and OPEN_VERB.match(words[i + 1]):
            terms.append("개방")  # '문을 열(어도)' = '개방': one term for the whole phrase
            skip.add(i + 1)
            continue
        # a counter after 몇 ('몇 퍼센트') stays: the answer line must carry that unit
        if word in TRAILING_WORDS or WH_WORD.match(word) or word in STOP_WORDS or LIGHT_PREDICATE.match(word):
            continue
        stem = _strip_particle(word)
        if len(stem) >= 2 and stem not in FRAME_NOUNS and _noun_stem(word) not in FRAME_NOUNS \
                and stem not in STOP_WORDS:
            terms.append(stem)
    return terms


# @feature F-C01 answer-evidence-select
def term_variants(term):
    """{term} + conservative stem ('신청하려면' -> '신청', stem >= 2 Hangul chars) + synonym-set members."""
    out = {term}
    if term not in NO_STEM:
        for ending in VERB_ENDINGS:
            stem = term[:-len(ending)]
            if term.endswith(ending) and len(stem) >= 2 and re.fullmatch(r"[가-힣]+", stem):
                if stem not in STOP_WORDS and stem not in FRAME_NOUNS:
                    out.add(stem)
                break
    # attested open-syllable verb stems only: the evidence may fuse an ending into the last syllable
    # ('남기' -> '남긴다'). Never applied generally: nouns/terms ('해지') must not gain '해진' etc.
    for word in list(out):
        if word in FUSING_VERB_STEMS:
            out |= {word[:-1] + chr(ord(word[-1]) + jong) for jong in (4, 8, 17)}  # ㄴ ㄹ ㅂ
    for word in list(out):
        for group in SYNONYMS:
            if word in group:
                out |= group
        for pattern, alternatives in PARAPHRASES:
            if pattern.match(word):
                out |= alternatives
    return out


# @feature F-C01 answer-evidence-select
def term_present(term, context, ordered=True):
    """True when the term or one of its conservative variants occurs, ignoring spacing.
    ordered=False: a completion term ('끝나면') in a question not asking timing matches any completion phrase."""
    if COMPLETION_QUESTION.match(term):
        if not ordered:
            return bool(COMPLETION_ANY.search(context))
        # '끝내면' asks what holds after completion: only an after-completion phrase counts
        return bool(COMPLETION_AFTER.search(context))
    flat = re.sub(r"\s+", "", context)
    return any(v in context or v in flat for v in term_variants(term))


# @feature F-C04 answer-conditions
def material_conditions(question):
    """Condition names the question makes material (absence, loss vs damage, medium, alternative, ...)."""
    names = [name for name, _, _ in CONDITIONS
             if CONDITION_QUESTION[name].search(FILING_NAME.sub(" ", question) if name == "medium_written" else question)]
    unlabeled = STATUS_LABEL.sub(" ", question)
    if INABILITY_COND.search(unlabeled) or ALT_QUESTION.search(unlabeled):
        names.append("alternative")
        # '할 수 없으면 대신 무엇을' uses 대신 as 'instead', not as a delegate acting for someone
        if "delegation" in names and not CONDITION_QUESTION["delegation"].search(question.replace("대신", " ")):
            names.remove("delegation")
    return names


# @feature F-C04 answer-conditions
def condition_supported(name, context):
    """True when the line (or its article title) affirmatively carries the condition."""
    if name == "alternative":
        return bool(INABILITY_COND.search(context)
                    or (INABILITY.search(context) and ALT_EVIDENCE.search(context)))
    return bool(CONDITION_EVIDENCE[name].search(context))


def _strip_actor(token):
    for particle in ACTOR_PARTICLES:
        if token.endswith(particle) and len(token) - len(particle) >= 2:
            return token[:-len(particle)], particle
    return token, None


# @feature F-C04 answer-conditions
def absence_binding(text, pattern=None):
    """-> (found, actors, joint). Actors whose absence the text states; joint when the absence is shared
    ('모두', '~도', or several actors)."""
    pattern = pattern or CONDITION_EVIDENCE["absence"]
    found, actors, joint = False, set(), False
    for m in pattern.finditer(text):
        found = True
        window = text[:m.start()]
        cuts = [c.end() for c in ABSENCE_BREAK.finditer(window)]
        if cuts:
            window = window[cuts[-1]:]
        for raw in window.split()[-4:]:
            token = re.sub(r"[^\w]", "", raw)
            if token in ADDITIVE_WORDS:
                joint = True
                continue
            stem, particle = _strip_actor(token)
            if (re.fullmatch(r"[가-힣]{2,}", stem) and stem not in ACTOR_STOP and stem not in ADDITIVE_WORDS
                    and not ACTOR_BAD_END.search(stem)):
                actors.add(stem)
                joint = joint or particle in ADDITIVE_PARTICLES
    return found, actors, joint or len(actors) >= 2


# @feature F-C04 answer-conditions
def substitution_asked(question):
    """'X가 부재하면 누가 대신 ~하나요': the only delegation word is the '누가 대신' substitution phrase."""
    return bool(CONDITION_QUESTION["absence"].search(question) and SUBSTITUTE_QUESTION.search(question)
                and not CONDITION_QUESTION["delegation"].search(SUBSTITUTE_QUESTION.sub(" ", question)))


# @feature F-C04 answer-conditions
def substitute_actor(text, absent, act):
    """Subject of the clause right after the line's absence clause, when it is a new actor (never one of the
    absent actors, never the act itself) and the asked act follows it:
    '관장이 부재하면 서무원이 교구 반출을 승인한다' -> '서무원'. None otherwise."""
    if not act:
        return None
    absent = set(absent) | absence_binding(text)[1]
    for m in CONDITION_EVIDENCE["absence"].finditer(text):
        words = re.split(r"[.;!?]", text[m.end():])[0].split()
        for i, raw in enumerate(words[:5]):
            stem, particle = _strip_actor(re.sub(r"[^\w]", "", raw))
            if (particle not in SUBJECT_PARTICLES or not re.fullmatch(r"[가-힣]{2,}", stem) or stem in ACTOR_STOP
                    or ACTOR_BAD_END.search(stem) or term_present(act, stem)):
                continue
            if stem not in absent and term_present(act, " ".join(words[i + 1:])):
                return stem
            break
    return None


def _absence_bound(question, evidence):
    _, q_actors, q_joint = question
    _, e_actors, e_joint = evidence
    if q_joint != e_joint:
        return False
    if not q_actors:
        return len(e_actors) <= 1
    if not e_actors:
        return False
    return q_actors <= e_actors if q_joint else q_actors == e_actors


def _absence_ok(asked, text, title=None):
    """The line's absence clause binds the asked actor(s). An actor-less clause ('부재 시에는') counts only
    when the article title names exactly the asked single actor ('제7조(부서장의 직무대행)')."""
    head = ARTICLE_HEAD.match(text)
    title = title or (head.group(3) if head else None)
    bound = absence_binding(text)
    if not bound[0] and title:
        bound = absence_binding(title)
    if not bound[0]:
        return True  # absence carried only by context the binding cannot read; condition check decides
    if not bound[1] and not bound[2] and title and asked[1] and not asked[2]:
        named = {_strip_actor(t)[0] for t in re.findall(r"[가-힣]+", title)}
        return asked[1] <= named
    return _absence_bound(asked, bound)


def _bare_noun(word):
    """A plain noun usable as a modifier ('임시', '전자', '자문'): no particle, no verb/adnominal ending."""
    return (bool(re.fullmatch(r"[가-힣]{2,}", word)) and word not in MODIFIER_STOP and _strip_particle(word) == word
            and not ADNOMINAL_END.search(word) and not WH_WORD.match(word) and word not in TRAILING_WORDS
            and word not in STOP_WORDS and word not in FRAME_NOUNS and not LIGHT_PREDICATE.match(word))


# @feature F-C04 answer-conditions
def modifier_pairs(question):
    """[(modifier, head)] for adjacent plain-noun pairs ('임시 출입증을' -> ('임시', '출입증')).
    Pairs never span an article reference: in '점검 지침 제3조에서 바닥이' the document name '지침' does
    not modify '바닥'."""
    pairs = []
    for segment in re.split(r"제\s*\d+\s*(?:조|항)(?:\s*의\s*\d+)?\S*", question):
        pairs += _segment_pairs(_question_words(segment))
    return pairs


def _segment_pairs(words):
    pairs = []
    for mod, word in zip(words, words[1:]):
        head = _strip_particle(word)
        # a condition word ('망가진 측정기') is checked by the condition rules, not as an object modifier
        if any(p.search(mod) for p in CONDITION_QUESTION.values()):
            continue
        if _bare_noun(mod) and _bare_noun(head) and not EDITION_WORD.match(mod):
            pairs.append((mod, head))
    return pairs


# @feature F-C04 answer-conditions
def modifier_conflicts(question, text, context):
    """[(asked, found, head)]: the line speaks of the asked head noun under a different modifier and never
    mentions the asked one ('임시 출입증' vs '전자 출입증' / '임시출입증' vs '전자출입증')."""
    flat = re.sub(r"\s+", "", context)
    out = []
    for mod, head in modifier_pairs(question):
        if mod in flat or term_present(mod, context):
            continue
        for occ in re.finditer(re.escape(head), text):
            before = text[:occ.start()]
            prefix = re.search(r"[가-힣]*$", before).group(0)
            if prefix:
                other = prefix if len(prefix) >= 2 else None
            else:
                prev = re.search(r"(\S+)\s+$", before)
                other = prev.group(1) if prev else None
            if other and other != mod and _bare_noun(other):
                out.append((mod, other, head))
                break
    for word in _question_words(question):
        asked = _strip_particle(word)
        if len(asked) < 4 or not _bare_noun(asked) or asked in flat or term_present(asked, context):
            continue
        if any(p.search(asked) for p in CONDITION_QUESTION.values()):
            continue
        for token in re.findall(r"[가-힣]+", text):
            found = _strip_particle(token)
            n = 0
            while n < min(len(asked), len(found)) and asked[-1 - n] == found[-1 - n]:
                n += 1
            if n >= 2 and len(asked) - n >= 2 and len(found) - n >= 2 and _bare_noun(found):
                out.append((asked[:-n], found[:-n], asked[-n:]))
                break
    return out


# @feature F-C04 answer-scope
def scope_conflict(question, cand, titles):
    """Named document/room scope: a noun of the question that names another candidate document's title
    ('보관실') while this document's title names a sibling instead ('자료실' - same final syllable) and
    the line itself never mentions the asked one. Untitled documents are never judged."""
    title = cand.get("doc_title")
    if not title:
        return None
    flat_title = re.sub(r"\s+", "", title)
    flat_line = re.sub(r"\s+", "", cand["excerpt"] + " " + (cand.get("article_title") or ""))
    others = [re.sub(r"\s+", "", t) for t in titles if t != title]
    tokens = {_strip_particle(t) for t in re.findall(r"[가-힣]+", title)}
    for word in _question_words(question):
        asked = _noun_stem(word)
        if (not _bare_noun(asked) or EDITION_WORD.match(asked) or asked in flat_title or asked in flat_line
                or not any(asked in other for other in others)):
            continue
        for token in tokens:
            if (len(token) >= 2 and token[-1] == asked[-1] and asked not in token and token not in asked
                    and _bare_noun(token)):
                return (asked, token)
    return None


def document_title(rows, structure=None):
    """The document's own title row (first row, when it is a header and not an article/sentence/question)."""
    if not rows:
        return None
    structure = structure if structure is not None else resolve_structure(rows)
    line, text = rows[0]
    s, t = structure.get(line) or {}, text.strip()
    if (not t or s.get("article") or s.get("item") or s.get("paragraph") or t[:1] in CIRCLED
            or HEADER_LABEL.match(t) or t.endswith("?") or SENTENCE_END.search(t)):
        return None
    return H_TITLE_LABEL.sub("", t, count=1).strip() or None


# @feature F-C01 answer-evidence-select
def deadline_request(question):
    """'strict' (a period/deadline must be stated), 'event' (plain 언제: a period or a triggering event),
    or None."""
    if DEADLINE_STRICT.search(question):
        return "strict"
    if DEADLINE_EVENT.search(question):
        return "event"
    return None


def _edition_source_text(question):
    """The question without old-edition phrases that are only the object/topic of the asked handling act
    ('개정 후 예전 판은 삭제되나요', '옛 판을 소송 서면에 인용해도'). Kept: a year-named edition ('2023년 구판은'),
    a source form ('예전 판에서는', '구판에 따르면'), and any phrase followed by another object ('~을/를')."""
    focus, mode = question_focus(question)
    if mode != "exact" or not EDITION_ACTION.match(focus):
        return question
    out, last = [], 0
    for m in OLD_EDITION_OBJECT.finditer(question):
        if re.search(rf"(?<!\d){YEAR}\s*년?\s*(?:도\s*)?$", question[:m.start()]):
            continue  # a named year edition stays a strict request
        if re.search(r"[가-힣](?:을|를)(?![가-힣])", question[m.end():]):
            continue  # another object follows: the edition is the source of a rule about that object
        out += [question[last:m.start()], " "]
        last = m.end()
    return "".join(out) + question[last:]


# @feature F-C04 answer-edition
def edition_request(question):
    """None, or {"years": [..], "status": "current"|"old"|None, "ambiguous": bool}.
    Only explicit requests count: a 4-digit year needs an edition suffix ('2023년판', '2023년 기준').
    An unnamed old edition that is only the object of a handling act ('예전 판은 삭제되나요') is no request;
    any other edition named in the same question still is."""
    question = _edition_source_text(question)
    years = sorted({int(m.group(1)) for m in Q_EDITION_YEAR.finditer(question)})
    current, old = bool(Q_CURRENT.search(question)), bool(Q_OLD.search(question))
    if not years and not current and not old:
        return None
    return {"years": years, "status": "current" if current and not old else "old" if old and not current else None,
            "ambiguous": len(years) > 1 or (current and old)}


def _year(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 1900 <= value <= 2099 else None
    if isinstance(value, str):
        m = re.match(rf"^\s*({YEAR})(?!\d)", value)
        return int(m.group(1)) if m else None
    return None


def _norm_family(value):
    if not isinstance(value, str):
        return None
    key = re.sub(r"[^\w]|_", "", value).lower()
    return key if len(key) >= 2 else None


# @feature F-C04 answer-edition
def normalize_edition(meta, source="metadata"):
    """Explicit edition metadata -> {"year", "effective_year", "status", "family", "source", "conflict"} or None.
    Accepts year/edition_year, effective_year/effective_date, status/edition_status, family/doc_family."""
    if not isinstance(meta, dict):
        return None
    year = _year(meta.get("year", meta.get("edition_year")))
    effective = _year(meta.get("effective_year")) or _year(meta.get("effective_date"))
    raw_status = meta.get("status", meta.get("edition_status"))
    status = STATUS_ALIASES.get(raw_status.strip().lower()) if isinstance(raw_status, str) else None
    family = _norm_family(meta.get("family", meta.get("doc_family")))
    if year is None and effective is None and status is None and not meta.get("conflict"):
        return None
    return {"year": year, "effective_year": effective, "status": status, "family": family,
            "source": meta.get("source") or source, "conflict": bool(meta.get("conflict"))}


def _family_from_title(title):
    """Title with label, edition/status marks removed; bracket groups are dropped only if they carry such marks."""
    title = H_TITLE_LABEL.sub("", title, count=1)
    title = re.sub(r"[\[(（【〔<][^\])）】〕>]*[\])）】〕>]",
                   lambda m: " " if EDITION_MARK.search(m.group(0)) else m.group(0), title)
    for pattern in (H_EFFECTIVE, H_EDITION, H_REVISED, H_CURRENT, H_OLD):
        title = pattern.sub(" ", title)
    return _norm_family(re.sub(rf"{YEAR}\s*(?:년\s*(?:도)?)?|개정판|개정본|구판|신판|현행판|최신판", " ", title))


def _bracket_years(text):
    """Years of bracket groups holding one year and only edition words: '(2023년 구판)', '[2024]'."""
    out = set()
    for m in H_BRACKET.finditer(text):
        inner = m.group(1)
        years = {int(y) for y in re.findall(rf"(?<!\d)({YEAR})(?!\d)", inner)}
        if len(years) != 1:
            continue
        rest = re.sub(rf"(?<!\d){YEAR}(?!\d)\s*(?:년\s*(?:도\s*)?)?", " ", inner)
        if all(token in BRACKET_EDITION_TOKENS for token in re.findall(r"[^\s,·/;:：]+", rest)):
            out |= years
    return out


def _title_years(title):
    """Edition year written as part of the title row itself: leading '2024년 X', trailing 'X 2024'."""
    title = H_TITLE_LABEL.sub("", title, count=1)
    return {int(m.group(1)) for pattern in (H_TITLE_LEADING, H_TITLE_TRAILING) for m in [pattern.search(title)] if m}


# @feature F-C04 answer-edition
def document_edition(rows, structure=None):
    """rows: [(line, excerpt)] of ONE doc_id+version in line order. Reads only the leading header rows
    (<= HEADER_MAX_ROWS, before any article/paragraph/item, never a Q/A label or a sentence)."""
    structure = structure if structure is not None else resolve_structure(rows)
    header = []
    for line, text in rows[:HEADER_MAX_ROWS]:
        s = structure.get(line) or {}
        t = text.strip()
        if s.get("article") or s.get("item") or s.get("paragraph") or t[:1] in CIRCLED:
            break
        if not t or HEADER_LABEL.match(t) or t.endswith("?") or SENTENCE_END.search(t):
            break
        header.append(t)
    if not header:
        return None
    effective, editions, revised, status = set(), set(), set(), set()
    for i, t in enumerate(header):
        row_effective = {int(g) for m in H_EFFECTIVE.finditer(t) for g in m.groups() if g}
        row_revised = {int(g) for m in H_REVISED.finditer(t) for g in m.groups() if g}
        effective |= row_effective
        revised |= row_revised
        editions |= {int(g) for m in H_EDITION.finditer(t) for g in m.groups() if g}
        editions |= _bracket_years(t)
        if i == 0:  # a bare year in the title row; years already read as 시행/개정 dates stay those
            editions |= _title_years(t) - row_effective - row_revised
        if H_CURRENT.search(t):
            status.add("current")
        if H_OLD.search(t):
            status.add("old")
    if not (effective or editions or revised or status):
        return None
    year = next(iter(editions)) if len(editions) == 1 else (max(revised) if not editions and revised else None)
    return {"year": year, "effective_year": next(iter(effective)) if len(effective) == 1 else None,
            "status": next(iter(status)) if len(status) == 1 else None,
            "family": _family_from_title(header[0]), "source": "header",
            "conflict": len(effective) > 1 or len(editions) > 1 or len(status) > 1}


# @feature F-C04 answer-edition
def merge_edition(meta, header):
    """Explicit metadata wins; a header that disagrees on year/effective_year/status marks a conflict."""
    meta = normalize_edition(meta)
    if meta is None or header is None:
        return meta or header
    merged = dict(meta, source="metadata+header", conflict=meta["conflict"] or header["conflict"])
    for key in ("year", "effective_year", "status"):
        if merged[key] is None:
            merged[key] = header[key]
        elif header[key] is not None and header[key] != merged[key]:
            merged["conflict"] = True
    merged["family"] = merged["family"] or header["family"]
    return merged


def _derived_status(editions):
    """{(doc_id, version): "current"|"old"} from trusted years only, within one family, when every member
    has the same kind of year and at least two editions differ. Otherwise nothing is derived."""
    families, derived = {}, {}
    for key, ed in editions.items():
        if ed["family"]:
            families.setdefault(ed["family"], []).append((key, ed))
    for members in families.values():
        for field in ("effective_year", "year"):
            values = [ed[field] for _, ed in members]
            if all(v is not None for v in values) and len(set(values)) >= 2:
                latest = max(values)
                derived.update({key: "current" if v == latest else "old" for (key, _), v in zip(members, values)})
                break
    return derived


def _edition_check(request, cand, editions, derived):
    """-> (edition info for checks, rejection code or None)."""
    key = (cand["doc_id"], cand["version"])
    ed = editions.get(key)
    status, conflict = None, False
    if ed:
        status, conflict = ed["status"], ed["conflict"]
        if key in derived:
            conflict = conflict or (status is not None and status != derived[key])
            status = status or derived[key]
    info = {"doc_id": cand["doc_id"], "line": cand["line"], "status": status,
            "year": ed and ed["year"], "effective_year": ed and ed["effective_year"],
            "family": ed and ed["family"], "source": ed and ed["source"], "conflict": conflict}
    if request is None:
        if conflict:
            return info, "EDITION_AMBIGUOUS"
        return info, "EDITION_SUPERSEDED" if status == "old" else None
    if request["ambiguous"]:
        return info, "EDITION_REQUEST_AMBIGUOUS"
    if not ed:
        return info, "EDITION_UNKNOWN"
    if conflict:
        return info, "EDITION_AMBIGUOUS"
    if request["years"]:
        have = {ed["year"], ed["effective_year"]} - {None}
        if not have:
            return info, "EDITION_UNKNOWN"
        if request["years"][0] not in have:
            return info, "EDITION_MISMATCH"
    if request["status"]:
        if status is None:
            return info, "EDITION_UNKNOWN"
        if status != request["status"]:
            return info, "EDITION_MISMATCH"
    return info, None


# @feature F-C03 answer-structure
def resolve_structure(rows):
    """rows: [(line, excerpt)] of ONE doc_id+version in line order.
    -> {line: {"article", "paragraph", "item", "article_title"}}. Context never crosses a line that is
    neither an article header, a circled paragraph, nor an item; callers never mix documents."""
    out, article, title, paragraph = {}, None, None, None
    for line, text in rows:
        item = None
        head = ARTICLE_HEAD.match(text)
        stripped = text.lstrip()
        if head:
            article = head.group(1) + (f"의{head.group(2)}" if head.group(2) else "")
            title = head.group(3)
            paragraph = CIRCLED.get(text[head.end():][:1])
        elif stripped[:1] in CIRCLED and article:
            paragraph = CIRCLED[stripped[0]]
        elif (m := ITEM_HEAD.match(text)) and article:
            item = m.group(1)
        else:
            article, title, paragraph = None, None, None
        out[line] = {"article": article, "paragraph": paragraph, "item": item, "article_title": title}
    return out


# @feature F-C01 answer-evidence-select
def answer_body(excerpt):
    """Drop a leading article header ('제3조(개정 등록) ') or 'FAQ 답변:' label; keep the rest verbatim."""
    return HEADER.sub("", excerpt, count=1).strip()


# @feature F-C01 answer-evidence-select
def compose_answer(question, candidates, pool=5):
    """candidates: fused order, each {doc_id, version, line, fused_rank, excerpt}. Pure function."""
    if not isinstance(pool, int) or isinstance(pool, bool) or pool < 1:
        raise ValueError("pool은 1 이상의 정수여야 합니다.")
    asked = articles_asked(question)
    deadline_kind = deadline_request(question)
    deadline = deadline_kind is not None
    focus, mode = question_focus(question)
    request = edition_request(question)
    conditions = material_conditions(question)
    absence_asked = (absence_binding(question, CONDITION_QUESTION["absence"]) if "absence" in conditions
                     else None)
    # '부재하면 누가 대신': a line naming another actor as the doer of the asked act states the substitution
    substitution = "delegation" in conditions and absence_asked is not None and substitution_asked(question)
    pairs = modifier_pairs(question)
    terms = question_terms(question) if mode == "coverage" else []
    aspects = aspect_request(question)
    # '점검을 끝내면': the line must itself place its rule after completion (never before / during it)
    # only when the timing is asked (언제/며칠/기한); a mere mention ('끝나면 폐기하나요?') is a condition
    after_completion = deadline_kind is not None and any(COMPLETION_QUESTION.match(w)
                                                         for w in _question_words(question))
    principle = bool(PRINCIPLE_QUESTION.search(question)) and "exception" not in conditions
    if request:  # '2023년판', '현행' select the edition; they are not content the line must repeat
        terms = [t for t in terms if not EDITION_WORD.match(t)]
    editions = {}
    for cand in candidates:
        ed = normalize_edition(cand.get("edition"))
        if ed:
            editions.setdefault((cand["doc_id"], cand["version"]), ed)
    derived = _derived_status(editions)
    # edition-aware: look past the pool, since the right edition is often ranked below the wrong one
    aware = request is not None or bool(derived) or any(ed["status"] == "old" or ed["conflict"]
                                                         for ed in editions.values())
    titles = {cand["doc_title"] for cand in candidates if cand.get("doc_title")}
    scope = candidates if asked or aware else candidates[:pool]
    considered, coverage, passed, edition_log = [], [], [], []
    for cand in scope:
        text = cand["excerpt"]
        # structure from fetch_candidates; a bare candidate falls back to its own header
        article = cand["article"] if "article" in cand else line_article(text)
        context = text + " " + (cand.get("article_title") or "")
        rejected, share = [], 0
        if text.rstrip().endswith("?"):
            rejected.append("QUESTION_LINE")
        if asked and article not in asked:
            rejected.append("ARTICLE_MISMATCH")
        if deadline_kind == "strict" and not DURATION.search(text):
            rejected.append("NO_DURATION")
        elif deadline_kind == "event" and not EVENT_TIME.search(text):
            rejected.append("NO_TIME")
        if mode == "exact":
            if not term_present(focus, text):
                rejected.append("PREDICATE_ABSENT")
        elif terms or aspects:
            hits = (sum(term_present(term, context, ordered=after_completion) for term in terms)
                    + sum(aspect_present(kind, text) for kind in aspects))
            share = hits / (len(terms) + len(aspects))
            coverage.append({"doc_id": cand["doc_id"], "line": cand["line"],
                             "fused_rank": cand["fused_rank"], "coverage": round(share, 4)})
            if share < COVERAGE_MIN:
                rejected.append("LOW_COVERAGE")
        elif not asked:  # nothing to check against and no named article: not evidence
            rejected.append("LOW_COVERAGE")
        # every asked value aspect must be stated concretely by the line itself (color AND shape)
        if aspects and not all(aspect_present(kind, text) for kind in aspects):
            rejected.append("ASPECT_VALUE_ABSENT")
        if after_completion and not COMPLETION_AFTER.search(text):
            rejected.append("EVENT_ORDER_UNSUPPORTED")
        # '원칙적으로' asks the general rule: a line opening with '다만' states the exception instead
        if principle and EXCEPTION_LEAD.search(answer_body(text)):
            rejected.append("EXCEPTION_LINE")
        if any(not (condition_supported(name, context)
                    or (name == "delegation" and substitution and substitute_actor(text, absence_asked[1], focus)))
               for name in conditions):
            rejected.append("CONDITION_UNSUPPORTED")
        elif absence_asked is not None and not _absence_ok(absence_asked, text, cand.get("article_title")):
            rejected.append("ABSENCE_ACTOR_MISMATCH")
        if modifier_conflicts(question, text, context):
            rejected.append("MODIFIER_MISMATCH")
        if scope_conflict(question, cand, titles):
            rejected.append("SCOPE_MISMATCH")
        if aware:
            info, code = _edition_check(request, cand, editions, derived)
            edition_log.append(info)
            if code:
                rejected.append(code)
        considered.append({"doc_id": cand["doc_id"], "line": cand["line"],
                           "fused_rank": cand["fused_rank"], "rejected": rejected})
        if not rejected:
            passed.append((share if mode == "coverage" and (terms or aspects) else 0, cand))
            if not aware and (mode == "exact" or not (terms or aspects)):
                break
    # fail closed when surviving evidence spans more than one edition of the same document family
    ambiguous = False
    if aware and passed:
        spans = {}
        for _, cand in passed:
            key = (cand["doc_id"], cand["version"])
            ed = editions.get(key)
            family = ed["family"] if ed and ed["family"] else key
            spans.setdefault(family, set()).add(
                (ed["year"], ed["effective_year"], ed["status"] or derived.get(key)) if ed else key)
        ambiguous = any(len(v) > 1 for v in spans.values())
    checks = {"articles_asked": asked, "deadline_question": deadline, "deadline_kind": deadline_kind,
              "modifier_pairs": pairs, "absence_actors": sorted(absence_asked[1]) if absence_asked else [],
              "predicate": focus,
              "focus_mode": mode, "terms": terms, "aspects": aspects, "after_completion": after_completion,
              "coverage_min": COVERAGE_MIN,
              "pool": "all" if asked or aware else pool, "considered": considered, "coverage": coverage,
              "edition_request": request, "conditions": conditions, "editions": edition_log,
              "edition_ambiguous": ambiguous}
    if not passed or ambiguous:
        return {"status": "no_evidence", "answer": NO_EVIDENCE, "citations": [], "checks": checks}
    best = max(share for share, _ in passed)
    chosen = next(cand for share, cand in passed if share == best)  # ties: fused order
    citation = {k: chosen[k] for k in ("doc_id", "version", "line", "fused_rank", "excerpt")}
    citation["article"] = chosen["article"] if "article" in chosen else line_article(chosen["excerpt"])
    citation["paragraph"] = chosen.get("paragraph")
    citation["item"] = chosen.get("item")
    return {"status": "answered", "answer": answer_body(chosen["excerpt"]),
            "citations": [citation], "checks": checks}


# @feature F-C02 answer-question
def fetch_candidates(db, fused):
    """Re-read each fused candidate's excerpt (same version required) and the article/paragraph it
    belongs to, computed from the rows of the same doc_id+version, in one short read transaction.
    The document's edition (leading header rows of that same snapshot, merged with any explicit
    `edition` metadata on the fused entry) is attached as `edition` only when something was found."""
    if db.in_transaction:
        raise RuntimeError("검색 연결에 열린 트랜잭션이 있습니다.")
    db.execute("BEGIN")
    try:
        found, structure, headers, doc_titles = {}, {}, {}, {}
        for f in fused:
            row = db.execute("SELECT version, excerpt FROM evidence WHERE doc_id = ? AND line = ?",
                             (f["doc_id"], f["line"])).fetchone()
            if row is None or row[0] != f["version"]:
                raise SearchFailure("FTS_INDEX_MISMATCH", "답변 후보 원문이 검색 시점의 버전과 다릅니다.",
                                    feature=FEATURE, step="answer_evidence_lookup",
                                    details={"candidate": f, "evidence_version": row and row[0]})
            found[(f["doc_id"], f["line"])] = row[1]
            doc = (f["doc_id"], f["version"])
            if doc not in structure:
                rows = db.execute("SELECT line, excerpt FROM evidence WHERE doc_id = ? AND version = ? "
                                  "ORDER BY line", doc).fetchall()
                structure[doc] = resolve_structure(rows)
                headers[doc] = document_edition(rows, structure[doc])
                doc_titles[doc] = document_title(rows, structure[doc])
    finally:
        if db.in_transaction:
            db.execute("ROLLBACK")
    out = []
    for f in fused:
        doc = (f["doc_id"], f["version"])
        cand = dict(f, excerpt=found[(f["doc_id"], f["line"])], **structure[doc][f["line"]])
        if doc_titles[doc]:
            cand["doc_title"] = doc_titles[doc]
        edition = merge_edition(f.get("edition"), headers[doc])
        if edition is not None:
            cand["edition"] = edition
        elif "edition" in cand:
            del cand["edition"]  # unusable metadata is not passed on as if it were trusted
        out.append(cand)
    return out


# @feature F-C02 answer-question
def answer_question(db, encoder, question, *, pool=5, trace_id=None, **search_params):
    record = hybrid_search(db, encoder, question, trace_id=trace_id or new_trace_id(), **search_params)
    candidates = fetch_candidates(db, record["fused"])
    result = compose_answer(question, candidates, pool)
    return {"mode": "answer", **result,
            "search": {k: record[k] for k in ("trace_id", "status", "counts", "params")}}


def main(argv=None, factory=None):
    parser = argparse.ArgumentParser(description="검색 B 기반 추출형 답변 (근거 1행 인용 또는 근거 없음)")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--pool", type=int, default=5, help="조항 번호가 없을 때 살펴볼 결합 상위 후보 수")
    parser.add_argument("question")
    args = parser.parse_args(argv)
    if not args.question.strip():
        parser.error("질문을 입력하세요.")
    if args.pool < 1:
        parser.error("pool은 1 이상의 정수여야 합니다.")
    trace_id = new_trace_id()
    db = None
    try:
        db = open_readonly(args.db)
        db.execute("BEGIN")
        try:
            require_index(index_status(db), step="preflight_index_check")
        finally:
            if db.in_transaction:
                db.execute("ROLLBACK")
        encoder = load_encoder(args.model_dir, factory)
        result = answer_question(db, encoder, args.question, pool=args.pool, trace_id=trace_id)
    except SearchFailure as failure:
        emit_json({"mode": "answer", "status": "error", "trace_id": trace_id,
                   "error": failure.to_dict()})
        emit_text(failure.fail_lines(trace_id, f"db={args.db}"), sys.stderr)
        return failure.exit_code
    finally:
        if db is not None:
            db.close()
    emit_json(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
