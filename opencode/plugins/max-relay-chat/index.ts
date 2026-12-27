import { randomUUID } from "node:crypto";
import { mkdir, open, readFile, stat, unlink } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";

// Max Relay's NAS endpoint accepts only the basic chat-completions shape.
// Request-level declarations and tool/reasoning metadata that the endpoint
// does not understand are removed; ordinary conversation turns are retained.
const TARGET_URL = "https://hanstree.synology.me:8443/max-relay/v1/chat/completions";
const CLIENT_URL = "https://hanstree.synology.me:8443/max-relay";
const CLIENT_PATH = ".config/max-relay/opencode-client.json";
const IMAGE_OUTPUT_DIR = join(homedir(), "Pictures", "Max-Relay");
const TS_OLLAMA_CHAT_URL = "http://127.0.0.1:11435/v1/chat/completions";
const TS_OLLAMA_TAGS_URL = "http://127.0.0.1:11435/api/tags";
const TS_OLLAMA_CHECK_TIMEOUT_MS = 1_800;

const IMAGE_POLL_INTERVAL_MS = 2_000;
const IMAGE_TOTAL_TIMEOUT_MS = 560_000;
const IMAGE_REQUEST_TIMEOUT_MS = 30_000;
const IMAGE_CANCEL_TIMEOUT_MS = 5_000;
const IMAGE_INTENT_POLL_INTERVAL_MS = 500;
const IMAGE_INTENT_TOTAL_TIMEOUT_MS = 8_000;
const IMAGE_INTENT_REQUEST_TIMEOUT_MS = 5_000;
const IMAGE_INTENT_CONTEXT_MAX_CHARS = 4_000;
const IMAGE_INTENT_PREVIOUS_CONTEXT_MAX_CHARS = 400;
const MAX_SESSION_IMAGE_PROMPTS = 20;
const MAX_TRACKED_SESSIONS = 50;
const IMAGE_CLARIFICATION_REPLY = "어떤 장면을 그릴지 알려 주세요.";
const SSE_PING_INTERVAL_MS = 5_000;

const OUTPUT_LIMIT_KEYS = [
  "max_tokens",
  "max_completion_tokens",
  "max_output_tokens",
  "max_new_tokens",
];
const TOOL_DECLARATION_KEYS = [
  "tools",
  "functions",
  "tool_choice",
  "function_call",
  "parallel_tool_calls",
];
const SAMPLING_KEYS = [
  "temperature",
  "top_p",
  "top_k",
  "top_s",
  "min_p",
  "frequency_penalty",
  "presence_penalty",
  "repetition_penalty",
  "seed",
  "logit_bias",
];

async function loadClientToken(): Promise<string | null> {
  try {
    const filePath = `${homedir()}/${CLIENT_PATH}`;
    const info = await stat(filePath);

    // Refuse group/other-readable or otherwise non-owner-only token files.
    if ((info.mode & 0o777) !== 0o600) {
      return null;
    }

    const raw = await readFile(filePath, "utf8");
    const client = JSON.parse(raw) as unknown;
    if (!client || typeof client !== "object" || Array.isArray(client)) {
      return null;
    }

    const record = client as Record<string, unknown>;
    if (record.url !== CLIENT_URL) {
      return null;
    }
    if (typeof record.token !== "string" || record.token.length === 0) {
      return null;
    }

    return record.token;
  } catch {
    // Missing, unreadable, malformed, or insecure client files are ignored.
    return null;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

// The relay accepts only plain string message content. Content may be a string
// or an array of string/text parts; text parts are joined in order while other
// structured data is dropped.
function contentToText(content: unknown): string | null {
  if (typeof content === "string") {
    return content;
  }
  if (!Array.isArray(content)) {
    return null;
  }

  const parts: string[] = [];
  for (const part of content) {
    if (typeof part === "string") {
      parts.push(part);
    } else if (isRecord(part) && part.type === "text" && typeof part.text === "string") {
      parts.push(part.text);
    }
  }
  return parts.join("");
}

// A user turn containing an image or other non-text attachment cannot be
// represented faithfully as text. Keep its original content so the NAS rejects
// the request, rather than dropping the turn or the attachment here.
function hasNonTextAttachment(content: unknown): boolean {
  if (!Array.isArray(content)) {
    return false;
  }

  return content.some((part) => {
    if (typeof part === "string") {
      return false;
    }
    return !(isRecord(part) && part.type === "text" && typeof part.text === "string");
  });
}

function sanitizeMessage(message: unknown): Record<string, unknown> | null {
  if (!isRecord(message)) {
    return null;
  }

  const { role, content } = message;
  if (typeof role !== "string" || role === "tool" || role === "function") {
    return null;
  }
  if (role === "user" && hasNonTextAttachment(content)) {
    return { role, content };
  }

  const text = contentToText(content);
  if (text === null) {
    return null;
  }
  if (role === "assistant" && text.length === 0) {
    return null;
  }
  return { role, content: text };
}

function sanitizePayload(payload: Record<string, unknown>): Record<string, unknown> {
  for (const key of OUTPUT_LIMIT_KEYS) {
    delete payload[key];
  }
  for (const key of TOOL_DECLARATION_KEYS) {
    delete payload[key];
  }
  for (const key of SAMPLING_KEYS) {
    delete payload[key];
  }

  // stream_options only exists to ask for usage accounting; NAS does not use it.
  delete payload.stream_options;

  // The NAS endpoint does not accept the tool-execution and reasoning envelope
  // OpenCode carries from providers such as Ollama. Remove those fields from
  // the outbound copy only; ordinary turns keep their content and order.
  // Tool arguments/results are discarded as structured data, never serialized.
  const clean: Record<string, unknown> = {};
  for (const key of ["model", "messages", "stream"]) {
    if (Object.prototype.hasOwnProperty.call(payload, key)) {
      clean[key] = payload[key];
    }
  }
  if (Array.isArray(clean.messages)) {
    clean.messages = clean.messages
      .map(sanitizeMessage)
      .filter((message) => message !== null && message !== undefined);
  }
  // The relay flattens all roles into a single text prompt. Keep its real
  // capabilities explicit even after older turns that simulated tool use.
  if (Array.isArray(clean.messages) && clean.messages.some(m => m?.role === "user")) {
    clean.messages = [...clean.messages, {
      role: "system",
      content: "현재 맥스 릴레이는 일반 대화는 글로 답하며, 이미지 생성 요청은 이미지를 생성해 보여 줄 수 있습니다. 이 턴에서는 이미지 생성 도구를 실제로 호출하지 않았으므로 이미지 생성 시도, 도구 꺼짐·거부·연결 상태 등 모르는 사실, 성공 여부, 생성 이미지 경로나 링크를 꾸며내지 마세요. 도구가 선택되지 않은 일반 대화에서는 /image 같은 명령어 사용을 유도하지 마세요. 이 연결에서는 사용자 기기, 파일, 앱, 인터넷에 직접 접근하거나 명령을 실행할 수 없습니다. 이전 답변의 실행 기록은 실제 확인 근거가 아닙니다. 도구 호출이나 실행 결과를 흉내 내거나 확인했다고 말하지 마세요. 직접 확인을 부탁받으면 확인할 수 없다고 짧게 말하세요. 사용법을 물을 때만 확실히 아는 화면 조작법 하나를 안내하세요. 명령어나 코드, 실행 기록은 사용자가 명시적으로 요청한 경우에만 예시로 보여 주세요. 외국어 추임새나 혼잣말은 생략하세요. 마지막 사용자 요청에 짧고 자연스러운 한국어로 바로 답하세요.",
    }];
  }
  return clean;
}

const KO_NEGATION_RE =
  /(?:그리지\s*마|생성하지\s*마|만들지\s*마|(?:그려|만들어|생성해|제작해|뽑아)\s*주지\s*마|하지\s*마|안\s*그려|안\s*만들|안\s*생성|필요\s*없|원하지\s*않|말고)/;
const KO_QUESTION_OR_EXPLAIN_RE =
  /(?:어떻게|방법|원리|설명|알려\s*줘|알려줘|알려\s*주세요|알려주세요|무엇|뭐야|가능해|가능한가|가능한지|할\s*수\s*있|되나요|되니|인가요|차이|비교)/;
const EN_NEGATION_RE =
  /\b(?:don't|do not|never|stop|avoid|without|no)\s+(?:generate|create|draw|make|paint|render|sketch)\b/i;
const EN_QUESTION_OR_EXPLAIN_RE =
  /\b(?:how\s+to|how\s+do|what\s+is|can\s+you\s+explain|explain|describe|why|whether|does\s+it)\b/i;

const KO_IMAGE_NOUN_RE =
  /(?:그림|이미지|사진|일러스트|포스터|배경화면|아이콘|로고|장면|풍경|삽화|초상화|스케치|컷)/;
const KO_IMAGE_ACTION_RE =
  /(?:생성(?:해|해서|해\s*줘|해줘|해\s*주세요|해주세요)|만들(?:어|어서|어\s*줘|어줘|어\s*주세요|어주세요)|그려(?:\s*줘|줘|\s*주세요|주세요|서)|제작(?:해|해서|해\s*줘|해줘|해\s*주세요|해주세요)|뽑아(?:\s*줘|줘|\s*주세요|주세요))/;
const KO_DIRECT_DRAW_RE =
  /(?:그려\s*(?:줘|주세요|주라|보여\s*(?:줘|주세요))|그려서\s*(?:이\s*대화에\s*)?보여\s*(?:줘|주세요))/;
const EN_IMAGE_GENERATE_RE =
  /\b(?:generate|create|make|render|produce)\s+(?:me\s+)?(?:a|an|the)?\s*(?:[a-z0-9-]+\s+){0,3}(?:image|picture|photo|illustration|artwork|drawing|painting|poster|wallpaper|portrait|icon|logo)\b/i;
const EN_DIRECT_DRAW_RE =
  /\b(?:draw|paint|sketch)\s+(?:me\s+)?(?:a|an|the)\s+\S+/i;
const KO_NON_IMAGE_NOUN_RE =
  /(?:문서|코드|보고서|기사|에세이|소설|편지|이메일|메일|메시지|문장|문단|요약|번역|목록|리스트|테이블|함수|클래스|스크립트|프로그램|쿼리|SQL|JSON|HTML|CSS|마크다운|파일|계획|초안|답변|대답|댓글|영상|동영상|(?:^|[\s,.'"(])(?:글|표)(?:을|를|은|는|이|가|도|로|만|[\s,.!?]|$))/i;
const EN_NON_IMAGE_NOUN_RE =
  /\b(?:document|doc|code|text|article|essay|story|poem|letter|email|message|sentence|paragraph|summary|translation|list|table|function|class|script|program|query|file|plan|draft|answer|reply|comment|video)\b/i;
const KO_IMAGE_FOLLOWUP_RE =
  /(?:(?:다시|새로)\s*(?:만들(?:어|어서|어\s*줘|어줘|어\s*주세요|어주세요)|그려(?:\s*줘|줘|\s*주세요|주세요|서)?|생성(?:해|해서|해\s*줘|해줘|해\s*주세요|해주세요)|제작(?:해|해서|해\s*줘|해줘|해\s*주세요|해주세요)|뽑아(?:\s*줘|줘|\s*주세요|주세요))|한\s*번\s*더(?:\s*(?:부탁(?:해|해요|합니다|드려요|드립니다)|해\s*줘|해줘|해\s*주세요|해주세요|만들(?:어\s*줘|어줘|어\s*주세요|어주세요)|그려(?:\s*줘|줘|\s*주세요|주세요)|생성(?:해\s*줘|해줘|해\s*주세요|해주세요)|뽑아(?:\s*줘|줘|\s*주세요|주세요)))?(?:\s*[.!~]*)?$)/;
const EN_IMAGE_FOLLOWUP_RE =
  /\b(?:regenerate|redraw|(?:generate|create|make|draw|paint|render)\s+(?:it\s+)?again|one\s+more\s+time)\b/i;
const PLUGIN_IMAGE_SUCCESS_RE =
  /^!\[생성 이미지\]\(([^\r\n)]*[\\/]Max-Relay[\\/][0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.jpg)\)\n\n\[이미지 열기\]\(\1\)$/i;

function extractPlainUserText(message: unknown): string | null {
  if (!isRecord(message) || message.role !== "user" || hasNonTextAttachment(message.content)) {
    return null;
  }
  const rawText = contentToText(message.content);
  if (rawText === null) {
    return null;
  }
  const text = rawText.trim();
  return text.length > 0 ? text : null;
}

function extractPlainAssistantText(message: unknown): string | null {
  if (!isRecord(message) || message.role !== "assistant") {
    return null;
  }
  const rawText = contentToText(message.content);
  if (rawText === null) {
    return null;
  }
  const text = rawText.trim();
  return text.length > 0 ? text : null;
}

function extractPluginImagePath(message: unknown): string | null {
  if (!isRecord(message) || message.role !== "assistant") {
    return null;
  }
  const rawText = contentToText(message.content);
  if (rawText === null) {
    return null;
  }
  const match = PLUGIN_IMAGE_SUCCESS_RE.exec(rawText.trim());
  return match ? match[1] : null;
}

function isPluginImageSuccessMessage(message: unknown): boolean {
  return extractPluginImagePath(message) !== null;
}

function isBlockedImageText(text: string): boolean {
  return (
    KO_NEGATION_RE.test(text) ||
    KO_QUESTION_OR_EXPLAIN_RE.test(text) ||
    EN_NEGATION_RE.test(text) ||
    EN_QUESTION_OR_EXPLAIN_RE.test(text)
  );
}

function isBareOrReferentialImageRequest(text: string): boolean {
  const normalized = text
    .replace(/^\/image\b/i, " ")
    .replace(
      /(^|[\s.,!?~'"`()[\]{}:;/\\-])(?:그거|그걸|그것(?:을|을요|도|만)?|이거|이걸|이것(?:을|을요|도|만)?|저거|저걸|저것(?:을|을요|도|만)?|방금|아까|위의?|직전(?:의)?|앞(?:의)?|그대로|똑같이|이대로|저대로|한\s*번(?:\s*더)?|한번(?:\s*더)?|다시|새로|또|좀|제발|빨리|바로|지금|그냥|것|거)(?:을|를|은|는|이|가|로|으로|도|만|요)?(?=$|[\s.,!?~'"`()[\]{}:;/\\-])/g,
      "$1 ",
    )
    .replace(
      /(^|[\s.,!?~'"`()[\]{}:;/\\-])(?:그림|이미지|사진|일러스트|장면|풍경)(?:을|를|은|는|이|가|로|으로|도|만)?(?=$|[\s.,!?~'"`()[\]{}:;/\\-])/g,
      "$1 ",
    )
    .replace(
      /(^|[\s.,!?~'"`()[\]{}:;/\\-])(?:그려\s*(?:줘|주세요|주라|줄래|볼래|봐|보여\s*(?:줘|주세요|줄래)?)|그려서\s*(?:이\s*대화에\s*)?보여\s*(?:줘|주세요|줄래)?|만들어\s*(?:줘|주세요|주라|줄래|봐)|생성해\s*(?:줘|주세요|주라|줄래|봐)|제작해\s*(?:줘|주세요|주라|줄래)|뽑아\s*(?:줘|주세요|주라|줄래)|부탁해(?:요)?|부탁드립니다|해\s*(?:줘|주세요|줄래))(?=$|[\s.,!?~'"`()[\]{}:;/\\-])/g,
      "$1 ",
    )
    .replace(
      /\b(?:please|can|could|would|you|draw|paint|sketch|generate|create|make|render|produce|me|it|that|this|one|a|an|the|image|picture|photo|illustration|artwork|drawing|painting|scene|again|as|is|just|same)\b/gi,
      " ",
    )
    .replace(/[\s.,!?~'"`()[\]{}:;/\\-]+/g, "")
    .trim();

  return normalized.length === 0;
}

const KO_IMAGE_MODIFICATION_RE =
  /(?:바꿔|바꾸|변경|수정|고쳐|추가|넣어|빼\s*(?:줘|주세요|고)?|없애|제거|더\s*(?:밝|어둡|따뜻|차갑|선명|흐리|크게|작게|가깝|멀리|진하|연하|화려|단순|귀엽|멋지|풍성|많이|조금)|덜\s*\S+|조금\s*더|좀\s*더|느낌으로|분위기로|스타일로|화풍으로|색감으로|색상으로|톤으로|배경(?:을|은|이|도|만|으로)?|시간대|해\s*질\s*무렵|노을|석양|일출|일몰|밤(?:으로|에|이면|하늘)?|낮(?:으로|에|이면)?|새벽|아침|저녁|겨울|여름|봄|가을|비\s*오는|눈\s*오는|흐린|맑은|안개|구도|시점|각도|표정|포즈|자세|조명|빛|그림자|수채화|유화|만화|애니|실사|흑백|파스텔|네온|빈티지|미니멀|거기(?:에|서)?|여기(?:에|서)?)/;
const EN_IMAGE_MODIFICATION_RE =
  /\b(?:change|modify|adjust|tweak|make\s+it|turn\s+it|add|remove|without|brighter|darker|warmer|cooler|sunset|sunrise|night|morning|evening|rainy|snowy|background|lighting|color|colour|style|watercolor|oil\s+painting|anime|realistic|monochrome|black\s+and\s+white|pastel|vintage|pose|expression|angle)\b/i;

const EN_IMAGE_NOUN_RE =
  /\b(?:image|picture|photo|illustration|artwork|drawing|painting|poster|wallpaper|portrait|icon|logo|sketch|scene)\b/i;
const KO_REFUSAL_OR_EXEC_RESULT_RE =
  /(?:할\s*수\s*없|불가능|거부|거절|확인할\s*수\s*없|접근할\s*수\s*없|실패했|오류가\s*발생|취소되었|만료되었|시간이\s*초과|인증\s*설정을\s*확인|저장하지\s*못했|지원하지\s*않|권한이\s*없|죄송하지만|실행\s*결과|종료\s*코드|통과했|완료되었|커밋했|빌드\s*(?:성공|실패))/;
const EN_REFUSAL_OR_EXEC_RESULT_RE =
  /\b(?:cannot|can't|unable\s+to|sorry|failed|error|timed\s*out|expired|cancelled|canceled|not\s+supported|permission\s+denied|don't\s+have\s+access|exit\s+code|stdout|stderr|build\s+(?:succeeded|failed)|tests?\s+(?:passed|failed))\b/i;
const GENERIC_GREETING_OR_ACK_RE =
  /^(?:안녕(?:하세요|하십니까)?|반가워(?:요)?|네|예|응|어|좋아(?:요)?|알겠(?:어|어요|습니다)|감사(?:해|해요|합니다)|고마워(?:요)?|괜찮아(?:요)?|글쎄(?:요)?|잘\s*모르겠(?:어|어요|습니다)|ok(?:ay)?|yes|no|sure|thanks|thank\s+you|hello|hi|hey)[\s.!~]*$/i;

function hasImageRequestCue(text: string): boolean {
  return (
    KO_IMAGE_NOUN_RE.test(text) ||
    KO_IMAGE_ACTION_RE.test(text) ||
    KO_DIRECT_DRAW_RE.test(text) ||
    EN_IMAGE_GENERATE_RE.test(text) ||
    EN_DIRECT_DRAW_RE.test(text) ||
    EN_IMAGE_NOUN_RE.test(text)
  );
}

function isAssistantImagePromptQuestion(text: string | null): boolean {
  if (!text) {
    return false;
  }
  if (text === IMAGE_CLARIFICATION_REPLY) {
    return true;
  }
  const hasImageTerm =
    KO_IMAGE_NOUN_RE.test(text) ||
    EN_IMAGE_NOUN_RE.test(text) ||
    /(?:그릴|그려|draw|paint|sketch|generate)/i.test(text);
  const asksForInput =
    text.endsWith("?") ||
    text.endsWith("？") ||
    /(?:알려\s*주세요|알려\s*줘|말씀해\s*주세요|설명해\s*주세요|원하시|what\s+would\s+you\s+like|please\s+describe)/i.test(
      text,
    );
  return hasImageTerm && asksForInput;
}

const GREETING_ONLY_RE =
  /^(?:(?:안녕(?:하세요|하십니까)?|반가워(?:요)?|고마워(?:요)?|감사(?:해요|합니다)|좋은\s*(?:아침|하루|저녁|밤)(?:이야|이에요|입니다|\s*(?:보내(?:세요)?|되세요))?(?:요)?|hello|hi|hey|thanks|thank\s+you)(?:[\s,.!~?？]+|$))+$/i;
const GENERAL_WISH_RE = /(?:면\s*(?:좋겠|좋을\s*(?:것|거)\s*같)|고\s*싶)/;
const OPEN_HELP_OFFER_RE = /(?:도와\s*드릴|도울|help\s+you)/i;

function isPlainConversationTurn(text: string, previousAssistant: string | null): boolean {
  if (
    GENERIC_GREETING_OR_ACK_RE.test(text) ||
    GREETING_ONLY_RE.test(text) ||
    GENERAL_WISH_RE.test(text)
  ) {
    return true;
  }
  // An everyday answer to the assistant's preceding (non-visual) question.
  // Callers exclude image prompt questions; a generic offer of help does not count.
  return (
    previousAssistant !== null &&
    /(?:[?？]|(?:알려\s*주세요|말씀해\s*주세요)[.!]?)$/.test(previousAssistant) &&
    !OPEN_HELP_OFFER_RE.test(previousAssistant)
  );
}

function isUsableVisualSceneDescription(text: string | null): boolean {
  if (!text) {
    return false;
  }
  const trimmed = text.trim();
  if (trimmed.length < 4) {
    return false;
  }
  if (
    trimmed === IMAGE_CLARIFICATION_REPLY ||
    trimmed.endsWith("?") ||
    trimmed.endsWith("？") ||
    isBlockedImageText(trimmed) ||
    isBareOrReferentialImageRequest(trimmed) ||
    GENERIC_GREETING_OR_ACK_RE.test(trimmed) ||
    KO_REFUSAL_OR_EXEC_RESULT_RE.test(trimmed) ||
    EN_REFUSAL_OR_EXEC_RESULT_RE.test(trimmed) ||
    KO_NON_IMAGE_NOUN_RE.test(trimmed) ||
    EN_NON_IMAGE_NOUN_RE.test(trimmed)
  ) {
    return false;
  }
  const meaningfulChars = trimmed.replace(/[\s.,!?~'"`()[\]{}:;/\\-]+/g, "");
  return meaningfulChars.length >= 6;
}

function isPreviousImageModificationRequest(text: string): boolean {
  if (isBareOrReferentialImageRequest(text)) {
    return false;
  }
  return KO_IMAGE_MODIFICATION_RE.test(text) || EN_IMAGE_MODIFICATION_RE.test(text);
}

const INTENT_CONTEXT_RELEVANCE_RE =
  /(?:그거|그걸|그것|이거|이걸|이것|저거|저걸|저것|방금|아까|위의?|직전|앞의?|이번엔|이번에는|대신|다시|새로|한\s*번\s*더|한번\s*더|그대로|똑같이|그림|이미지|사진|일러스트|장면|풍경|그려|만들어|생성|바꿔|수정|느낌으로|분위기로|스타일로|배경|해\s*질\s*무렵|\b(?:it|that|this|again|instead|same|previous|above|draw|paint|sketch|image|picture|photo|illustration|scene|sunset|background|style)\b)/i;

function shouldIncludePreviousContextForIntent(
  latestText: string,
  hasPreviousImage: boolean,
): boolean {
  if (hasPreviousImage) {
    return true;
  }
  return (
    isBareOrReferentialImageRequest(latestText) ||
    INTENT_CONTEXT_RELEVANCE_RE.test(latestText)
  );
}

function sanitizeContextText(raw: string, maxLength = IMAGE_INTENT_CONTEXT_MAX_CHARS): string {
  let text = raw
    .replace(/<(?:think|thinking|reasoning|tool_call|tool_response|function_call|function_result)\b[^>]*>[\s\S]*?<\/(?:think|thinking|reasoning|tool_call|tool_response|function_call|function_result)>/gi, " ")
    .replace(/<(?:think|thinking|reasoning|tool_call|tool_response|function_call|function_result)\b[^>]*>[\s\S]*$/gi, " ")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/```[\s\S]*$/g, " ")
    .replace(/-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)/gi, " ")
    .replace(/^[ \t]*(?:(?:\$|#)\s+\S|(?:stdout|stderr|exit\s*code)\s*:|Traceback \(most recent call last\):|at\s+\S+\s+\([^)]+:\d+:\d+\)).*$/gim, " ")
    .replace(/!\[[^\]]*]\([^)]*\)/g, " ")
    .replace(/\[([^\]]+)]\(([^)]*)\)/g, (_match, label: string, target: string) => {
      const trimmedLabel = label.trim();
      if (trimmedLabel === "이미지 열기" || /^(?:https?:\/\/|file:\/\/|\/|~\/|[A-Za-z]:\\)/i.test(target.trim())) {
        return trimmedLabel === "이미지 열기" ? " " : trimmedLabel;
      }
      return trimmedLabel;
    })
    .replace(/\b(?:https?|file):\/\/\S+/gi, " ")
    .replace(/(?:^|[\s('"\[])(?:~\/|\/(?:Users|home|tmp|var|etc|opt|private|Volumes|srv|root|proc|sys|run|mnt|media|usr|bin|sbin|lib)\/|[A-Za-z]:\\)[^\s)'"\]]+/g, " ")
    .replace(/\b(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|auth[_-]?token)\s*[:=]\s*["']?[^\s"'`,;]+["']?/gi, " ")
    .replace(/\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g, " ")
    .replace(/\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g, " ")
    .replace(/\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]+|Bearer\s+[A-Za-z0-9._-]{16,})\b/g, " ")
    .replace(/^[ \t]*#{1,6}[ \t]+/gm, "")
    .replace(/^[ \t]*>[ \t]?/gm, "")
    .replace(/[*_`~]/g, "")
    .replace(/\r\n?/g, "\n")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  if (text.length > maxLength) {
    text = text.slice(0, maxLength).trim();
  }
  return text;
}

function sanitizePromptForGeneration(raw: string): string {
  return sanitizeContextText(raw, IMAGE_INTENT_CONTEXT_MAX_CHARS);
}

type PreviousTurnContext = {
  hasPreviousImage: boolean;
  previousImagePath: string | null;
  previousUser: string | null;
  previousAssistant: string | null;
};

function extractPreviousTurnContext(messages: unknown[]): PreviousTurnContext {
  let hasPreviousImage = false;
  let previousImagePath: string | null = null;
  let previousAssistant: string | null = null;
  let previousUser: string | null = null;
  let sawAssistant = false;

  for (let i = messages.length - 2; i >= 0; i -= 1) {
    const msg = messages[i];
    if (!isRecord(msg) || typeof msg.role !== "string") {
      continue;
    }
    if (msg.role === "system" || msg.role === "developer" || msg.role === "tool" || msg.role === "function") {
      continue;
    }

    if (msg.role === "assistant" && !sawAssistant) {
      sawAssistant = true;
      const imagePath = extractPluginImagePath(msg);
      if (imagePath !== null) {
        hasPreviousImage = true;
        previousImagePath = imagePath;
      } else {
        const rawAssistant = extractPlainAssistantText(msg);
        if (rawAssistant !== null) {
          const cleaned = sanitizeContextText(rawAssistant);
          if (cleaned.length > 0) {
            previousAssistant = cleaned;
          }
        }
      }
      continue;
    }

    if (msg.role === "user") {
      const rawUser = extractPlainUserText(msg);
      if (rawUser !== null) {
        const slashMatch = /^\/image(?:\s+([\s\S]+))?$/i.exec(rawUser);
        const candidate = slashMatch ? (slashMatch[1]?.trim() ?? "") : rawUser;
        const cleaned = sanitizeContextText(candidate);
        if (cleaned.length > 0) {
          previousUser = cleaned;
        }
      }
      break;
    }
  }

  return {
    hasPreviousImage,
    previousImagePath,
    previousUser,
    previousAssistant,
  };
}

function extractExplicitImagePrompt(text: string): string | null {
  const slashMatch = /^\/image(?:\s+([\s\S]+))?$/i.exec(text);
  if (slashMatch) {
    const prompt = slashMatch[1]?.trim() ?? "";
    return prompt.length > 0 ? prompt : null;
  }

  if (isBlockedImageText(text) || isBareOrReferentialImageRequest(text)) {
    return null;
  }

  if (
    (KO_IMAGE_NOUN_RE.test(text) && KO_IMAGE_ACTION_RE.test(text)) ||
    KO_DIRECT_DRAW_RE.test(text) ||
    EN_IMAGE_GENERATE_RE.test(text) ||
    EN_DIRECT_DRAW_RE.test(text)
  ) {
    return text;
  }

  return null;
}

function isImageFollowUpRequest(text: string): boolean {
  if (/^\/image(?:\s|$)/i.test(text) || isBlockedImageText(text)) {
    return false;
  }
  if (KO_NON_IMAGE_NOUN_RE.test(text) || EN_NON_IMAGE_NOUN_RE.test(text)) {
    return false;
  }
  return KO_IMAGE_FOLLOWUP_RE.test(text) || EN_IMAGE_FOLLOWUP_RE.test(text);
}

function extractFollowUpImagePrompt(messages: unknown[], latestText: string): string | null {
  const chain: string[] = [];
  if (!isBareOrReferentialImageRequest(latestText)) {
    chain.push(latestText);
  }
  let cursor = messages.length - 1;

  while (cursor >= 2) {
    const prevAssistant = messages[cursor - 1];
    const prevUserText = extractPlainUserText(messages[cursor - 2]);
    if (prevUserText === null) {
      return null;
    }

    if (!isPluginImageSuccessMessage(prevAssistant)) {
      if (isImageFollowUpRequest(prevUserText)) {
        cursor -= 2;
        continue;
      }
      return null;
    }

    const slashMatch = /^\/image(?:\s+([\s\S]+))?$/i.exec(prevUserText);
    if (slashMatch) {
      const slashPrompt = slashMatch[1]?.trim() ?? "";
      if (slashPrompt.length > 0) {
        chain.unshift(slashPrompt);
        return chain.join("\n");
      }
      return null;
    }

    if (isImageFollowUpRequest(prevUserText) || isPreviousImageModificationRequest(prevUserText)) {
      if (!isBareOrReferentialImageRequest(prevUserText)) {
        chain.unshift(prevUserText);
      }
      cursor -= 2;
      continue;
    }

    if (isBareOrReferentialImageRequest(prevUserText)) {
      if (cursor >= 4) {
        const priorContext = extractPreviousTurnContext(messages.slice(0, cursor - 1));
        const fallbackScene = priorContext.previousUser && !isBareOrReferentialImageRequest(priorContext.previousUser)
          ? priorContext.previousUser
          : priorContext.previousAssistant;
        if (fallbackScene) {
          chain.unshift(fallbackScene);
          return chain.join("\n");
        }
      }
      return null;
    }

    chain.unshift(prevUserText);
    return chain.join("\n");
  }

  return null;
}

type ImageIntentAction = "generate" | "edit" | "chat" | "clarify";
type ImageIntentSource = "current" | "previousUser" | "previousAssistant";
type ImageIntentResult = {
  action: ImageIntentAction;
  source: ImageIntentSource;
};

type ClassifyImageIntentInput = {
  text: string;
  attachmentCount: number;
  hasPreviousImage: boolean;
  previousUser: string | null;
  previousAssistant: string | null;
};

async function classifyImageIntent(
  input: ClassifyImageIntentInput,
  modelId: string,
  signal?: AbortSignal,
): Promise<ImageIntentResult | null> {
  if (signal?.aborted) {
    return null;
  }
  const token = await loadClientToken();
  if (!token) {
    return null;
  }

  const requestId = randomUUID().replaceAll("-", "");
  const conversationId = randomUUID().replaceAll("-", "");
  const deadline = Date.now() + IMAGE_INTENT_TOTAL_TIMEOUT_MS;
  let askSubmitted = false;

  const safeText = sanitizeContextText(input.text);
  if (safeText.length === 0) {
    return null;
  }

  const intentPayload: Record<string, unknown> = {
    text: safeText,
    attachmentCount: input.attachmentCount,
    hasPreviousImage: input.hasPreviousImage,
  };
  if (input.previousUser) {
    const safePrevUser = sanitizeContextText(
      input.previousUser,
      IMAGE_INTENT_PREVIOUS_CONTEXT_MAX_CHARS,
    );
    if (safePrevUser.length > 0) {
      intentPayload.previousUser = safePrevUser;
    }
  }
  if (input.previousAssistant) {
    const safePrevAssistant = sanitizeContextText(
      input.previousAssistant,
      IMAGE_INTENT_PREVIOUS_CONTEXT_MAX_CHARS,
    );
    if (safePrevAssistant.length > 0) {
      intentPayload.previousAssistant = safePrevAssistant;
    }
  }

  try {
    const askRes = await postClientJson(
      "/ask",
      token,
      {
        request_id: requestId,
        conversation_id: conversationId,
        agent_id: "max",
        version: 6,
        capability: "image.intent",
        model_id: modelId,
        prompt: JSON.stringify(intentPayload),
      },
      signal,
      IMAGE_INTENT_REQUEST_TIMEOUT_MS,
    );

    if (!askRes.ok) {
      return null;
    }
    askSubmitted = true;

    while (Date.now() < deadline) {
      const remainingMs = deadline - Date.now();
      if (remainingMs <= 0) {
        break;
      }

      await sleepWithAbort(Math.min(IMAGE_INTENT_POLL_INTERVAL_MS, remainingMs), signal);

      const pollTimeoutMs = Math.min(
        IMAGE_INTENT_REQUEST_TIMEOUT_MS,
        Math.max(1_000, deadline - Date.now()),
      );
      const statusRes = await postClientJson(
        "/status",
        token,
        { request_id: requestId },
        signal,
        pollTimeoutMs,
      );

      if (!statusRes.ok || !statusRes.data) {
        return null;
      }

      const status = statusRes.data.status;
      if (status === "queued" || status === "running") {
        continue;
      }

      if (status === "done") {
        const rawAnswer = statusRes.data.answer;
        if (typeof rawAnswer !== "string") {
          return null;
        }
        try {
          const parsed = JSON.parse(rawAnswer) as unknown;
          if (!isRecord(parsed)) {
            return null;
          }
          const action =
            parsed.action === "generate" ||
            parsed.action === "edit" ||
            parsed.action === "chat" ||
            parsed.action === "clarify"
              ? parsed.action
              : "chat";
          const source: ImageIntentSource =
            action === "generate" &&
            (parsed.source === "current" ||
              parsed.source === "previousUser" ||
              parsed.source === "previousAssistant")
              ? parsed.source
              : "current";
          return { action, source };
        } catch {
          return null;
        }
      }

      return null;
    }

    if (askSubmitted) {
      await cancelImageRequestBestEffort(token, requestId);
    }
    return null;
  } catch {
    if (askSubmitted) {
      await cancelImageRequestBestEffort(token, requestId);
    }
    return null;
  }
}

type ResolvedImageDecision =
  | { kind: "generate"; prompt: string }
  | { kind: "clarify"; message: string }
  | { kind: "chat" };

function resolveImageDecisionFromIntent(
  intent: ImageIntentResult,
  messages: unknown[],
  latestText: string,
  context: PreviousTurnContext,
  previousImagePrompt: string | null,
): ResolvedImageDecision {
  if (intent.action === "chat" || isBlockedImageText(latestText)) {
    return { kind: "chat" };
  }
  if (intent.action === "clarify") {
    return { kind: "clarify", message: IMAGE_CLARIFICATION_REPLY };
  }

  const latestIsBare = isBareOrReferentialImageRequest(latestText);
  if (
    !context.hasPreviousImage &&
    !latestIsBare &&
    !hasImageRequestCue(latestText) &&
    !isAssistantImagePromptQuestion(context.previousAssistant) &&
    isPlainConversationTurn(latestText, context.previousAssistant)
  ) {
    return { kind: "chat" };
  }

  const combineWithPreviousImage = (): string | null => {
    if (previousImagePrompt) {
      return latestIsBare ? previousImagePrompt : `${previousImagePrompt}\n${latestText}`;
    }
    return extractFollowUpImagePrompt(messages, latestText);
  };

  const usablePreviousAssistant = isUsableVisualSceneDescription(context.previousAssistant)
    ? context.previousAssistant
    : null;
  const usablePreviousUser = isUsableVisualSceneDescription(context.previousUser)
    ? context.previousUser
    : null;

  let resolved: string | null = null;

  if (intent.action === "edit") {
    if (context.hasPreviousImage) {
      resolved = combineWithPreviousImage() ?? (latestIsBare ? null : latestText);
    } else if (!latestIsBare) {
      resolved = latestText;
    }
  } else if (intent.source === "previousUser") {
    if (context.hasPreviousImage) {
      resolved = combineWithPreviousImage();
    }
    if (resolved === null && usablePreviousUser) {
      resolved = latestIsBare ? usablePreviousUser : `${usablePreviousUser}\n${latestText}`;
    }
    if (resolved === null && latestIsBare && usablePreviousAssistant) {
      resolved = usablePreviousAssistant;
    }
  } else if (intent.source === "previousAssistant") {
    if (usablePreviousAssistant) {
      resolved = latestIsBare
        ? usablePreviousAssistant
        : `${usablePreviousAssistant}\n${latestText}`;
    } else if (latestIsBare && usablePreviousUser) {
      resolved = usablePreviousUser;
    }
  } else {
    if (latestIsBare) {
      if (context.hasPreviousImage) {
        resolved = combineWithPreviousImage();
      } else if (usablePreviousAssistant) {
        resolved = usablePreviousAssistant;
      } else if (usablePreviousUser) {
        resolved = usablePreviousUser;
      }
    } else if (context.hasPreviousImage && isPreviousImageModificationRequest(latestText)) {
      resolved = combineWithPreviousImage() ?? latestText;
    } else {
      resolved = latestText;
    }
  }

  if (resolved === null) {
    return { kind: "clarify", message: IMAGE_CLARIFICATION_REPLY };
  }

  const cleanPrompt = sanitizePromptForGeneration(resolved);
  if (cleanPrompt.length === 0) {
    return { kind: "clarify", message: IMAGE_CLARIFICATION_REPLY };
  }

  return { kind: "generate", prompt: cleanPrompt };
}

function extractFastPathImageDecision(payload: Record<string, unknown>): ResolvedImageDecision | null {
  const messages = payload.messages;
  if (!Array.isArray(messages) || messages.length === 0) {
    return null;
  }

  const text = extractPlainUserText(messages[messages.length - 1]);
  if (text === null) {
    return null;
  }

  const slashMatch = /^\/image(?:\s+([\s\S]+))?$/i.exec(text);
  if (slashMatch) {
    const slashPrompt = sanitizePromptForGeneration(slashMatch[1]?.trim() ?? "");
    if (slashPrompt.length > 0) {
      return { kind: "generate", prompt: slashPrompt };
    }
    return { kind: "clarify", message: IMAGE_CLARIFICATION_REPLY };
  }

  return null;
}

function createTimeoutController(
  parentSignal: AbortSignal | undefined,
  timeoutMs: number,
): { controller: AbortController; cleanup: () => void } {
  const controller = new AbortController();
  const onParentAbort = () => {
    controller.abort(parentSignal?.reason);
  };

  if (parentSignal) {
    if (parentSignal.aborted) {
      controller.abort(parentSignal.reason);
    } else {
      parentSignal.addEventListener("abort", onParentAbort, { once: true });
    }
  }

  const timer = setTimeout(() => {
    controller.abort(new Error("timeout"));
  }, timeoutMs);

  return {
    controller,
    cleanup: () => {
      clearTimeout(timer);
      if (parentSignal) {
        parentSignal.removeEventListener("abort", onParentAbort);
      }
    },
  };
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason ?? new Error("aborted"));
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new Error("aborted"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function postClientJson(
  path: string,
  token: string,
  body: Record<string, unknown>,
  parentSignal: AbortSignal | undefined,
  timeoutMs: number,
): Promise<{ ok: boolean; status: number; data: Record<string, unknown> | null }> {
  const { controller, cleanup } = createTimeoutController(parentSignal, timeoutMs);
  try {
    const res = await fetch(`${CLIENT_URL}${path}`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
      redirect: "error",
      signal: controller.signal,
    });
    let data: Record<string, unknown> | null = null;
    try {
      const parsed = (await res.json()) as unknown;
      if (isRecord(parsed)) {
        data = parsed;
      }
    } catch {
      data = null;
    }
    return { ok: res.ok, status: res.status, data };
  } finally {
    cleanup();
  }
}

async function cancelImageRequestBestEffort(token: string, requestId: string): Promise<void> {
  try {
    await postClientJson(
      "/cancel",
      token,
      { request_id: requestId },
      undefined,
      IMAGE_CANCEL_TIMEOUT_MS,
    );
  } catch {
    // Best-effort cancellation only.
  }
}

function decodeValidJpegBase64(encoded: unknown): Buffer | null {
  if (typeof encoded !== "string") {
    return null;
  }
  const stripped = encoded.replace(/\s+/g, "");
  if (stripped.length < 8 || stripped.length % 4 !== 0 || !/^[A-Za-z0-9+/]+={0,2}$/.test(stripped)) {
    return null;
  }
  const buf = Buffer.from(stripped, "base64");
  if (buf.length < 4) {
    return null;
  }
  // Verify JPEG SOI (FF D8 FF) and EOI (FF D9) markers.
  if (buf[0] !== 0xff || buf[1] !== 0xd8 || buf[2] !== 0xff) {
    return null;
  }
  if (buf[buf.length - 2] !== 0xff || buf[buf.length - 1] !== 0xd9) {
    return null;
  }
  return buf;
}

async function saveJpegExclusively(jpegBuffer: Buffer): Promise<string> {
  await mkdir(IMAGE_OUTPUT_DIR, { recursive: true, mode: 0o700 });
  const filePath = join(IMAGE_OUTPUT_DIR, `${randomUUID()}.jpg`);
  const handle = await open(filePath, "wx", 0o600);
  try {
    await handle.writeFile(jpegBuffer);
    await handle.sync();
    await handle.close();
    return filePath;
  } catch (err) {
    await handle.close().catch(() => {});
    await unlink(filePath).catch(() => {});
    throw err;
  }
}

async function generateImageReply(
  prompt: string,
  modelId: string,
  signal?: AbortSignal,
  onSaved?: (savedPath: string) => void,
): Promise<string> {
  const token = await loadClientToken();
  if (!token) {
    return "이미지를 생성할 수 없습니다. 클라이언트 인증 설정을 확인해 주세요.";
  }

  const requestId = randomUUID().replaceAll("-", "");
  const conversationId = randomUUID().replaceAll("-", "");
  const deadline = Date.now() + IMAGE_TOTAL_TIMEOUT_MS;
  let askSubmitted = false;

  try {
    const askRes = await postClientJson(
      "/ask",
      token,
      {
        request_id: requestId,
        conversation_id: conversationId,
        agent_id: "max",
        version: 4,
        capability: "image.generate",
        model_id: modelId,
        prompt,
      },
      signal,
      IMAGE_REQUEST_TIMEOUT_MS,
    );

    if (!askRes.ok) {
      return "이미지 생성 요청을 시작하지 못했습니다. 잠시 후 다시 시도해 주세요.";
    }
    askSubmitted = true;

    while (Date.now() < deadline) {
      const remainingMs = deadline - Date.now();
      if (remainingMs <= 0) {
        break;
      }

      await sleepWithAbort(Math.min(IMAGE_POLL_INTERVAL_MS, remainingMs), signal);

      const pollTimeoutMs = Math.min(IMAGE_REQUEST_TIMEOUT_MS, Math.max(1_000, deadline - Date.now()));
      const statusRes = await postClientJson(
        "/status",
        token,
        { request_id: requestId },
        signal,
        pollTimeoutMs,
      );

      if (!statusRes.ok || !statusRes.data) {
        return "이미지 생성 상태를 확인하지 못했습니다. 잠시 후 다시 시도해 주세요.";
      }

      const status = statusRes.data.status;
      if (status === "queued" || status === "running") {
        continue;
      }

      if (status === "done") {
        const jpegBuffer = decodeValidJpegBase64(statusRes.data.generated_image);
        if (!jpegBuffer) {
          return "생성된 이미지 데이터가 올바르지 않아 저장하지 못했습니다.";
        }
        try {
          const savedPath = await saveJpegExclusively(jpegBuffer);
          onSaved?.(savedPath);
          return `![생성 이미지](${savedPath})\n\n[이미지 열기](${savedPath})`;
        } catch {
          return "생성된 이미지를 로컬 파일로 저장하지 못했습니다.";
        }
      }

      if (status === "failed") {
        return "이미지 생성에 실패했습니다. 잠시 후 다시 시도해 주세요.";
      }
      if (status === "expired") {
        return "이미지 생성 요청이 만료되었습니다. 다시 시도해 주세요.";
      }
      if (status === "cancelled") {
        return "이미지 생성 요청이 취소되었습니다.";
      }

      return "이미지 생성 중 알 수 없는 상태가 반환되었습니다.";
    }

    if (askSubmitted) {
      await cancelImageRequestBestEffort(token, requestId);
    }
    return "이미지 생성 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요.";
  } catch {
    if (askSubmitted && signal?.aborted) {
      await cancelImageRequestBestEffort(token, requestId);
      return "이미지 생성 요청이 취소되었습니다.";
    }
    if (askSubmitted) {
      await cancelImageRequestBestEffort(token, requestId);
    }
    return "이미지 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.";
  }
}

function buildJsonCompletionResponse(model: string, content: string): Response {
  const body = {
    id: `chatcmpl-${randomUUID().replaceAll("-", "")}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model,
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
  };
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}

function buildStaticSseCompletionResponse(model: string, content: string): Response {
  const completionId = `chatcmpl-${randomUUID().replaceAll("-", "")}`;
  const created = Math.floor(Date.now() / 1000);
  const contentChunk = {
    id: completionId,
    object: "chat.completion.chunk",
    created,
    model,
    choices: [
      {
        index: 0,
        delta: { role: "assistant", content },
        finish_reason: null,
      },
    ],
  };
  const stopChunk = {
    id: completionId,
    object: "chat.completion.chunk",
    created,
    model,
    choices: [
      {
        index: 0,
        delta: {},
        finish_reason: "stop",
      },
    ],
  };
  const body =
    `data: ${JSON.stringify(contentChunk)}\n\n` +
    `data: ${JSON.stringify(stopChunk)}\n\n` +
    "data: [DONE]\n\n";

  return new Response(body, {
    status: 200,
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
    },
  });
}

function buildSseCompletionResponse(
  model: string,
  prompt: string,
  parentSignal?: AbortSignal,
  onSaved?: (savedPath: string) => void,
): Response {
  const encoder = new TextEncoder();
  const completionId = `chatcmpl-${randomUUID().replaceAll("-", "")}`;
  const streamAbort = new AbortController();
  let pingTimer: ReturnType<typeof setInterval> | null = null;
  let closed = false;

  const onParentAbort = () => {
    streamAbort.abort(parentSignal?.reason);
  };
  if (parentSignal) {
    if (parentSignal.aborted) {
      streamAbort.abort(parentSignal.reason);
    } else {
      parentSignal.addEventListener("abort", onParentAbort, { once: true });
    }
  }

  const cleanup = () => {
    if (pingTimer !== null) {
      clearInterval(pingTimer);
      pingTimer = null;
    }
    if (parentSignal) {
      parentSignal.removeEventListener("abort", onParentAbort);
    }
  };

  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      pingTimer = setInterval(() => {
        if (closed) {
          return;
        }
        try {
          controller.enqueue(encoder.encode(": ping\n\n"));
        } catch {
          cleanup();
        }
      }, SSE_PING_INTERVAL_MS);

      void (async () => {
        try {
          const content = await generateImageReply(prompt, model, streamAbort.signal, onSaved);
          if (closed) {
            return;
          }
          const created = Math.floor(Date.now() / 1000);
          const contentChunk = {
            id: completionId,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [
              {
                index: 0,
                delta: { role: "assistant", content },
                finish_reason: null,
              },
            ],
          };
          const stopChunk = {
            id: completionId,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [
              {
                index: 0,
                delta: {},
                finish_reason: "stop",
              },
            ],
          };
          controller.enqueue(encoder.encode(`data: ${JSON.stringify(contentChunk)}\n\n`));
          controller.enqueue(encoder.encode(`data: ${JSON.stringify(stopChunk)}\n\n`));
          controller.enqueue(encoder.encode("data: [DONE]\n\n"));
          closed = true;
          cleanup();
          controller.close();
        } catch {
          if (!closed) {
            closed = true;
            cleanup();
            try {
              controller.close();
            } catch {
              // Ignore close errors.
            }
          }
        }
      })();
    },
    cancel() {
      closed = true;
      streamAbort.abort(new Error("stream_cancelled"));
      cleanup();
    },
  });

  return new Response(stream, {
    status: 200,
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
    },
  });
}

async function isTsOllamaAvailable(parentSignal?: AbortSignal): Promise<boolean> {
  const { controller, cleanup } = createTimeoutController(
    parentSignal,
    TS_OLLAMA_CHECK_TIMEOUT_MS,
  );
  try {
    const res = await fetch(TS_OLLAMA_TAGS_URL, {
      method: "GET",
      redirect: "error",
      signal: controller.signal,
    });
    if (!res.ok) {
      return false;
    }
    const parsed = (await res.json()) as unknown;
    return isRecord(parsed) && Array.isArray(parsed.models);
  } catch {
    return false;
  } finally {
    cleanup();
  }
}

export default {
  id: "max-relay-chat",
  async setup({ session }) {
    const recentImagePromptsBySession = new Map<string, Map<string, string>>();
    const getEventSessionId = (event: unknown): string | null => {
      if (!isRecord(event) || typeof event.sessionID !== "string") {
        return null;
      }
      const trimmed = event.sessionID.trim();
      return trimmed.length > 0 ? trimmed : null;
    };
    const getSessionImagePrompt = (sessionId: string, savedPath: string): string | null => {
      const sessionPrompts = recentImagePromptsBySession.get(sessionId);
      if (!sessionPrompts) {
        return null;
      }
      recentImagePromptsBySession.delete(sessionId);
      recentImagePromptsBySession.set(sessionId, sessionPrompts);
      return sessionPrompts.get(savedPath) ?? null;
    };
    const recordSessionImagePrompt = (sessionId: string, savedPath: string, prompt: string) => {
      let sessionPrompts = recentImagePromptsBySession.get(sessionId);
      if (sessionPrompts) {
        recentImagePromptsBySession.delete(sessionId);
      } else {
        sessionPrompts = new Map<string, string>();
      }
      recentImagePromptsBySession.set(sessionId, sessionPrompts);

      if (sessionPrompts.has(savedPath)) {
        sessionPrompts.delete(savedPath);
      }
      sessionPrompts.set(savedPath, prompt);
      while (sessionPrompts.size > MAX_SESSION_IMAGE_PROMPTS) {
        const oldestKey = sessionPrompts.keys().next().value;
        if (oldestKey === undefined) {
          break;
        }
        sessionPrompts.delete(oldestKey);
      }
      while (recentImagePromptsBySession.size > MAX_TRACKED_SESSIONS) {
        const oldestSession = recentImagePromptsBySession.keys().next().value;
        if (oldestSession === undefined) {
          break;
        }
        recentImagePromptsBySession.delete(oldestSession);
      }
    };

    await session.hook("http.request", async (event) => {
      const req = event?.request;
      if (!req) {
        return;
      }

      if (req.url === TS_OLLAMA_CHAT_URL && req.method.toUpperCase() === "POST") {
        if (req.signal?.aborted) {
          return;
        }
        const available = await isTsOllamaAvailable(req.signal);
        if (req.signal?.aborted) {
          return;
        }
        if (!available) {
          event.response = new Response(
            JSON.stringify({
              error: {
                message:
                  "TS 연결이 끊겼습니다. 일반 맥스 모델로 바꾸거나 Tailscale을 연결해 주세요.",
                type: "invalid_request_error",
                code: "ts_unavailable",
              },
            }),
            {
              status: 400,
              headers: { "Content-Type": "application/json" },
            },
          );
        }
        return;
      }

      if (req.url !== TARGET_URL || req.method.toUpperCase() !== "POST") {
        return;
      }

      const existingAuth = req.headers.get("Authorization")?.trim();
      let fallbackToken: string | null = null;
      if (!existingAuth) {
        fallbackToken = await loadClientToken();
        if (!fallbackToken) {
          return;
        }
      }

      let payload;
      try {
        payload = await req.clone().json();
      } catch {
        return;
      }

      if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
        return;
      }

      const payloadRecord = payload as Record<string, unknown>;
      if (event?.kind === "primary") {
        const sessionId = getEventSessionId(event);
        const model =
          typeof payloadRecord.model === "string" && payloadRecord.model.trim().length > 0
            ? payloadRecord.model
            : "max";
        let decision = extractFastPathImageDecision(payloadRecord);
        if (decision === null) {
          const messages = payloadRecord.messages;
          const rawLatestText =
            Array.isArray(messages) && messages.length > 0
              ? extractPlainUserText(messages[messages.length - 1])
              : null;
          const latestText = rawLatestText !== null ? sanitizeContextText(rawLatestText) : "";
          if (latestText.length > 0 && Array.isArray(messages) && !isBlockedImageText(latestText)) {
            const context = extractPreviousTurnContext(messages);
            const previousImagePrompt =
              sessionId !== null && context.previousImagePath !== null
                ? getSessionImagePrompt(sessionId, context.previousImagePath)
                : null;
            const includePreviousContext = shouldIncludePreviousContextForIntent(
              latestText,
              context.hasPreviousImage,
            );
            const intent = await classifyImageIntent(
              {
                text: latestText,
                attachmentCount: 0,
                hasPreviousImage: context.hasPreviousImage,
                previousUser: includePreviousContext
                  ? (previousImagePrompt ?? context.previousUser)
                  : null,
                previousAssistant: includePreviousContext ? context.previousAssistant : null,
              },
              model,
              req.signal,
            );
            if (req.signal?.aborted) {
              return;
            }
            if (intent !== null) {
              decision = resolveImageDecisionFromIntent(
                intent,
                messages,
                latestText,
                context,
                previousImagePrompt,
              );
            } else if (
              isBareOrReferentialImageRequest(latestText) &&
              !context.hasPreviousImage &&
              !context.previousUser &&
              !context.previousAssistant
            ) {
              decision = { kind: "clarify", message: IMAGE_CLARIFICATION_REPLY };
            }
          }
        }
        if (decision?.kind === "clarify") {
          event.response =
            payloadRecord.stream === true
              ? buildStaticSseCompletionResponse(model, decision.message)
              : buildJsonCompletionResponse(model, decision.message);
          return;
        }
        if (decision?.kind === "generate") {
          const promptToGenerate = decision.prompt;
          const onSaved = (savedPath: string) => {
            if (sessionId !== null) {
              recordSessionImagePrompt(sessionId, savedPath, promptToGenerate);
            }
          };
          if (payloadRecord.stream === true) {
            event.response = buildSseCompletionResponse(
              model,
              promptToGenerate,
              req.signal,
              onSaved,
            );
            return;
          }
          const reply = await generateImageReply(
            promptToGenerate,
            model,
            req.signal,
            onSaved,
          );
          event.response = buildJsonCompletionResponse(model, reply);
          return;
        }
      }

      const cleanPayload = sanitizePayload(payloadRecord);
      const headers = new Headers(req.headers);
      if (fallbackToken) {
        headers.set("Authorization", `Bearer ${fallbackToken}`);
      }
      headers.delete("content-length");

      event.request = new Request(req, {
        headers,
        body: JSON.stringify(cleanPayload),
        redirect: "error",
      });
    });
  },
};
