import Anthropic from "@anthropic-ai/sdk";

/*
 * Exam tools for teachers (exams & results section only):
 *  - Google Forms import: reads every section of a public form (questions, choices, points, images).
 *    Section pages after the first are opened the way the "Next" button does; nothing is submitted.
 *  - AI (Netlify AI Gateway): structuring a teacher's PDF / Word exam into questions, finding the
 *    correct answers that a source does not include, generating curriculum-aligned I–VIII level exam
 *    banks and lesson materials. All AI responses are streamed so long jobs never hit the response timeout.
 */

// Claude Opus 5.5 always reasons before answering; "effort" sets how deeply (no temperature — the model rejects it).
const AI_MODEL = "claude-opus-5-5";
type Effort = "low" | "medium" | "high" | "xhigh" | "max";
let anthropic: Anthropic | null = null;
const ai = () => (anthropic ??= new Anthropic());

export class ToolError extends Error {
  status: number;
  constructor(message: string, status = 400) {
    super(message);
    this.status = status;
  }
}

/* ----------------------------- Google Forms ----------------------------- */

const FORM_HOSTS = new Set(["forms.gle", "docs.google.com", "forms.google.com"]);
const IMAGE_HOST_RE = /(^|\.)googleusercontent\.com$|^docs\.google\.com$/;
const MAX_FORM_PAGES = 40;
const MAX_IMAGE_BYTES = 6 * 1024 * 1024;
const UA = "Mozilla/5.0 (compatible; BioMongolExamImport/1.0)";

export type FormQuestion = {
  type: "mcq" | "multi" | "fill" | "match";
  prompt: string;
  options: string[] | null;
  optionImages?: (string | null)[];
  image?: string | null;
  points: number | null;
  long?: boolean;
  answer?: string;
  answers?: string[];
  answerSource?: "doc";
};

// Quiz grading data of one entry ([points, [[correct answer], ...], ...]) when the form exposes it.
function entryKey(entry: any): { answers: string[]; points: number | null } {
  const g = Array.isArray(entry?.[9]) ? entry[9] : null;
  if (!g) return { answers: [], points: null };
  const points = typeof g[0] === "number" && g[0] > 0 ? g[0] : null;
  const answers: string[] = [];
  const walk = (x: any) => {
    if (typeof x === "string") { if (x.trim()) answers.push(x.trim()); }
    else if (Array.isArray(x)) x.forEach(walk);
  };
  if (Array.isArray(g[1])) g[1].forEach((a: any) => walk(Array.isArray(a) ? a[0] : a));
  return { answers: [...new Set(answers)], points };
}

export type StoreImage = (data: ArrayBuffer, mimeType: string, fileName: string) => Promise<string>;

function formStartUrl(raw: string) {
  let u: URL;
  try {
    u = new URL(/^https?:\/\//i.test(raw.trim()) ? raw.trim() : "https://" + raw.trim());
  } catch {
    throw new ToolError("Google Form-ын холбоос буруу байна.");
  }
  if (!FORM_HOSTS.has(u.hostname)) throw new ToolError("Зөвхөн Google Form (forms.gle эсвэл docs.google.com/forms) холбоос оруулна уу.");
  if (u.hostname === "forms.gle") return `https://forms.gle${u.pathname}`;
  // docs.google.com/forms/(u/N/)d/(e/)ID/anything → viewform
  const m = u.pathname.match(/^\/forms(?:\/u\/\d+)?\/d\/(e\/)?([A-Za-z0-9_-]{10,})/);
  if (!m) throw new ToolError("Google Form-ын холбоос буруу байна.");
  return `https://docs.google.com/forms/d/${m[1] || ""}${m[2]}/viewform`;
}

function withEnglish(url: string) {
  const u = new URL(url);
  u.searchParams.set("hl", "en");
  return u.toString();
}

// Follows redirects only between Google Forms hosts (no requests to arbitrary addresses).
async function formFetch(url: string, init: RequestInit = {}): Promise<{ html: string; url: string }> {
  let current = url;
  for (let i = 0; i < 6; i++) {
    const host = new URL(current).hostname;
    if (host === "accounts.google.com" || host.endsWith(".accounts.google.com")) {
      throw new ToolError("Энэ Google Form нэвтрэлт шаарддаг (зөвхөн байгууллагын хэрэглэгчдэд нээлттэй). Form-ын тохиргооноос \"Restrict to users\" сонголтыг унтраагаад дахин оролдоно уу, эсвэл PDF болгож хэвлээд оруулна уу.", 400);
    }
    if (!FORM_HOSTS.has(host)) throw new ToolError("Google Form-ын холбоос өөр сайт руу шилжүүлж байна.");
    const res = await fetch(withEnglish(current), {
      ...init,
      redirect: "manual",
      headers: { "user-agent": UA, "accept-language": "en", ...(init.headers || {}) },
      signal: AbortSignal.timeout(20000),
    });
    if (res.status >= 300 && res.status < 400 && res.headers.get("location")) {
      current = new URL(res.headers.get("location")!, current).toString();
      init = { headers: init.headers }; // redirects continue as GET
      continue;
    }
    if (res.status === 404 || res.status === 410) throw new ToolError("Google Form олдсонгүй эсвэл устгагдсан байна.", 404);
    if (!res.ok) throw new ToolError(`Google Form-ыг нээж чадсангүй (${res.status}).`, 502);
    return { html: await res.text(), url: current };
  }
  throw new ToolError("Google Form-ын холбоос хэт олон удаа шилжүүлж байна.");
}

function decodeEntities(s: string) {
  return s
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)))
    .replace(/&amp;/g, "&");
}

function loadData(html: string): any[] {
  const m = html.match(/FB_PUBLIC_LOAD_DATA_\s*=\s*([\s\S]*?);\s*<\/script>/);
  if (!m) {
    if (/accounts\.google\.com/.test(html) && /signin/i.test(html)) {
      throw new ToolError("Энэ Google Form нэвтрэлт шаарддаг. Form-ыг нээлттэй болгоод дахин оролдоно уу.", 400);
    }
    throw new ToolError("Google Form-ын асуултуудыг уншиж чадсангүй. Form хаалттай (хариу авахгүй) байж магадгүй.", 422);
  }
  try {
    return JSON.parse(m[1]);
  } catch {
    throw new ToolError("Google Form-ын өгөгдлийг уншиж чадсангүй.", 422);
  }
}

type ItemHtml = { images: string[]; points: number | null };

// Splits a rendered form page into its items (by item id) with the images and points shown for each.
function pageItems(html: string, into: Map<number, ItemHtml>) {
  // Questions carry their id in data-params, image/video/text blocks in data-item-id.
  const re = /(?:data-params="%\.@\.\[|data-item-id=")(\d+)/g;
  const marks: { id: number; at: number }[] = [];
  let m: RegExpExecArray | null;
  while ((m = re.exec(html))) {
    const id = Number(m[1]);
    if (marks.length && marks[marks.length - 1].id === id) continue;
    marks.push({ id, at: m.index });
  }
  let added = 0;
  marks.forEach((mk, i) => {
    const seg = html.slice(mk.at, i + 1 < marks.length ? marks[i + 1].at : html.length);
    const images = [...seg.matchAll(/<img[^>]+src="(https:\/\/[^"]+)"/g)]
      .map((x) => decodeEntities(x[1]))
      .filter((src) => {
        try {
          return IMAGE_HOST_RE.test(new URL(src).hostname) && !/\/static\//.test(src);
        } catch {
          return false;
        }
      });
    const p = seg.match(/Total points possible for this question:\s*(\d+)/);
    if (!into.has(mk.id)) added++;
    into.set(mk.id, { images, points: p ? Number(p[1]) : null });
  });
  return added;
}

function hidden(html: string, name: string) {
  const m = html.match(new RegExp(`name="${name}" value="([^"]*)"`));
  return m ? decodeEntities(m[1]) : null;
}

// Placeholder answers so "Next" can open the following section (the form is never submitted).
function fillPage(items: any[], ids: Set<number>, body: URLSearchParams) {
  for (const it of items) {
    if (!ids.has(Number(it[0]))) continue;
    const type = it[3];
    for (const e of (it[4] || []) as any[]) {
      const entry = e?.[0];
      if (entry == null) continue;
      const opts = ((e[1] || []) as any[]).filter((o) => o && o[0] && !o[4]);
      if ([2, 3, 4, 5, 7].includes(type) && opts.length) body.append(`entry.${entry}`, String(opts[0][0]));
      else if (type === 9) {
        body.append(`entry.${entry}_year`, "2025");
        body.append(`entry.${entry}_month`, "1");
        body.append(`entry.${entry}_day`, "1");
      } else if (type === 10) {
        body.append(`entry.${entry}_hour`, "10");
        body.append(`entry.${entry}_minute`, "00");
      } else if (type === 0 || type === 1) body.append(`entry.${entry}`, "1");
    }
  }
}

async function fetchImage(src: string): Promise<{ data: ArrayBuffer; type: string } | null> {
  try {
    let url = src;
    // Ask for a large rendition (form image URLs end with a "=w123" size suffix).
    if (/=w\d+(-h\d+)?$/.test(url)) url = url.replace(/=w\d+(-h\d+)?$/, "=w1200");
    if (!IMAGE_HOST_RE.test(new URL(url).hostname)) return null;
    const res = await fetch(url, { headers: { "user-agent": UA }, signal: AbortSignal.timeout(20000) });
    if (!res.ok) return null;
    const type = (res.headers.get("content-type") || "").split(";")[0].trim().toLowerCase();
    if (!/^image\/(png|jpe?g|gif|webp|bmp)$/.test(type)) return null;
    const data = await res.arrayBuffer();
    if (data.byteLength > MAX_IMAGE_BYTES) return null;
    return { data, type };
  } catch {
    return null;
  }
}

async function mapLimit<T, R>(list: T[], limit: number, fn: (x: T, i: number) => Promise<R>): Promise<R[]> {
  const out: R[] = new Array(list.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: Math.min(limit, list.length) }, async () => {
      while (next < list.length) {
        const i = next++;
        out[i] = await fn(list[i], i);
      }
    }),
  );
  return out;
}

// A field label only (e.g. "Нэр:", "School (If student):"), not a question that starts with such a word.
const PERSONAL_RE = /^(таны |сурагчийн |your |student'?s? |full )?(нэр|овог|овог нэр|нэр овог|e-?mail( address)?|и-?мэйл|имэйл|цахим шуудан|анги|бүлэг|анги бүлэг|сургууль|утас|утасны дугаар|регистр|регистрийн дугаар|код|хүйс|нас|төрсөн огноо|name|full name|first name|last name|surname|class|section|school|phone|mobile( number)?|contact( number)?|index no\.?|roll no\.?|roll number|address|state|city|district|grade|gender|sex|age|date of birth|student id)\s*(\([^)]*\))?\s*[:：*.]?\s*$/i;

export async function importGoogleForm(rawUrl: string, storeImage: StoreImage) {
  const first = await formFetch(formStartUrl(rawUrl));
  const data = loadData(first.html);
  const items: any[] = Array.isArray(data?.[1]?.[1]) ? data[1][1] : [];
  if (!items.length) throw new ToolError("Энэ Google Form-д асуулт алга.", 422);
  const title = String(data?.[1]?.[8] || data?.[3] || "Google Form шалгалт").trim();
  const description = String(data?.[1]?.[0] || "").trim();

  // Render every section page to read its images and points.
  const seen = new Map<number, ItemHtml>();
  pageItems(first.html, seen);
  const warnings: string[] = [];
  const hasSections = items.some((it) => it[3] === 8);
  if (hasSections) {
    const action = (first.html.match(/<form action="(https:\/\/docs\.google\.com\/forms\/[^"?]+\/formResponse)[^"]*"/) || [])[1];
    let html = first.html;
    let pages = 1;
    while (action && pages < MAX_FORM_PAGES) {
      const currentIds = new Set<number>([...html.matchAll(/data-params="%\.@\.\[(\d+),/g)].map((x) => Number(x[1])));
      const body = new URLSearchParams();
      fillPage(items, currentIds, body);
      body.set("fvv", "1");
      body.set("partialResponse", hidden(html, "partialResponse") || "");
      body.set("pageHistory", hidden(html, "pageHistory") || "0");
      body.set("fbzx", hidden(html, "fbzx") || "");
      body.set("continue", "1");
      let next: { html: string };
      try {
        next = await formFetch(decodeEntities(action), {
          method: "POST",
          body: body.toString(),
          headers: { "content-type": "application/x-www-form-urlencoded" },
        });
      } catch (err) {
        console.error("Google Form next page:", err);
        break;
      }
      const added = pageItems(next.html, seen);
      if (!added) {
        break;
      }
      html = next.html;
      pages++;
    }
  }

  const sectionCount = items.filter((it) => it[3] === 8).length + 1;
  const unseenSections = hasSections && items.some((it) => [0, 1, 2, 3, 4, 5, 7, 11].includes(it[3]) && !seen.has(Number(it[0])));
  if (unseenSections) warnings.push("Form-ын зарим хэсгийг нээж чадаагүй тул тэдгээр асуултын зураг, оноо татагдаагүй байж магадгүй. Асуулт, хариултын хувилбарууд бүрэн татагдсан.");

  const questions: (FormQuestion & { _img: string[] })[] = [];
  let pendingContext: string[] = [];
  let pendingImage: string | null = null;
  const isQuiz = [...seen.values()].some((s) => s.points != null);
  let videoCount = 0;
  let unsupported = 0;
  let keyed = 0;

  for (const it of items) {
    const type = it[3];
    const qTitle = String(it[1] ?? "").trim();
    const qDesc = String(it[2] ?? "").trim();
    const shown = seen.get(Number(it[0]));
    const imgs = shown?.images || [];
    const points = shown?.points ?? null;

    if (type === 8) { pendingContext = []; pendingImage = null; continue; } // new section
    if (type === 6) { // title / description block: context for the next question
      const text = [qTitle, qDesc].filter(Boolean).join("\n");
      if (text) pendingContext.push(text);
      continue;
    }
    if (type === 11) { // standalone image: belongs to the next question
      if (qTitle) pendingContext.push(qTitle);
      pendingImage = imgs[0] || pendingImage;
      if (!imgs[0]) warnings.push(`"${qTitle || "Зураг"}" зургийг татаж чадсангүй.`);
      continue;
    }
    if (type === 12) { videoCount++; if (qTitle) pendingContext.push(`(Видео: ${qTitle})`); continue; }
    if (![0, 1, 2, 3, 4, 5, 7].includes(type)) { unsupported++; continue; }
    // Name / class / email style fields are not exam questions.
    // In a quiz, ungraded items (no points) are the student's details; pages that could not be opened
    // fall back to recognising such fields by their title.
    const personal = PERSONAL_RE.test(qTitle);
    if (isQuiz ? (shown ? !points : personal) : personal) continue;

    const promptBase = [...pendingContext, qTitle, qDesc].filter(Boolean).join("\n");
    const hasOwnImage = Array.isArray(it[9]) && it[9].length > 0;
    let imgIdx = 0;
    const qImage = hasOwnImage ? imgs[imgIdx++] || null : pendingImage;
    if (hasOwnImage && !imgs[0]) warnings.push(`"${qTitle.slice(0, 60)}" асуултын зургийг татаж чадсангүй.`);
    pendingContext = [];
    pendingImage = null;

    const entries: any[] = it[4] || [];
    if (type === 7) {
      // Grid: every row becomes its own matching question with the columns as choices.
      for (const row of entries) {
        const cols = ((row?.[1] || []) as any[]).map((c) => String(c?.[0] ?? "").trim()).filter(Boolean);
        const rowTitle = String(row?.[3]?.[0] ?? "").trim();
        if (cols.length < 2) continue;
        const rowKey = entryKey(row).answers.find((a) => cols.includes(a));
        if (rowKey) keyed++;
        questions.push({ type: "match", prompt: `${promptBase}\n→ ${rowTitle}`.trim(), options: cols, image: qImage, points: points ? Math.max(1, Math.round(points / entries.length)) : null, ...(rowKey ? { answer: rowKey, answerSource: "doc" as const } : {}), _img: [] });
      }
      continue;
    }
    if (type === 0 || type === 1) {
      const key = entryKey(entries[0]);
      if (key.answers.length) keyed++;
      questions.push({ type: "fill", prompt: promptBase, options: null, image: qImage, points: points ?? key.points, long: type === 1, ...(key.answers.length ? { answer: key.answers.join(" ; "), answerSource: "doc" as const } : {}), _img: [] });
      continue;
    }
    const raw = ((entries[0]?.[1] || []) as any[]).filter((o) => o && !o[4]);
    const options: string[] = [];
    const optionImages: (string | null)[] = [];
    raw.forEach((o, oi) => {
      const hasImg = Array.isArray(o[5]) && o[5].length > 0;
      const img = hasImg ? imgs[imgIdx++] || null : null;
      let text = String(o[0] ?? "").trim();
      if (!text) text = hasImg ? `Зураг ${String.fromCharCode(65 + oi)}` : "";
      if (!text) return;
      options.push(text);
      optionImages.push(img);
    });
    if (options.length < 2) { unsupported++; continue; }
    const key = entryKey(entries[0]);
    const correct = key.answers.filter((a) => options.includes(a));
    if (correct.length) keyed++;
    questions.push({
      type: type === 4 ? "multi" : "mcq",
      prompt: promptBase,
      options,
      optionImages: optionImages.some(Boolean) ? optionImages : undefined,
      image: qImage,
      points: points ?? key.points,
      ...(correct.length ? (type === 4 ? { answers: correct, answer: correct.join(" ; ") } : { answer: correct[0] }) : {}),
      ...(correct.length ? { answerSource: "doc" as const } : {}),
      _img: [],
    });
  }

  if (!questions.length) throw new ToolError("Google Form-оос шалгалтын асуулт олдсонгүй.", 422);
  if (videoCount) warnings.push(`${videoCount} видео хэсэг шалгалтад орохгүй (видеог тусад нь үзүүлнэ үү).`);
  if (unsupported) warnings.push(`${unsupported} асуулт (огноо, цаг, файл оруулах г.м.) шалгалтад хөрвүүлэх боломжгүй тул алгаслаа.`);

  // Copy every image into this site's storage so it keeps working for students.
  const urls = new Set<string>();
  for (const q of questions) {
    if (q.image) urls.add(q.image);
    (q.optionImages || []).forEach((u) => u && urls.add(u));
  }
  const stored = new Map<string, string | null>();
  await mapLimit([...urls], 6, async (u, i) => {
    const img = await fetchImage(u);
    if (!img) { stored.set(u, null); return; }
    const ext = img.type.split("/")[1].replace("jpeg", "jpg");
    stored.set(u, await storeImage(img.data, img.type, `google-form-image-${i + 1}.${ext}`));
  });
  let failed = 0;
  const out = questions.map(({ _img, ...q }) => {
    const image = q.image ? stored.get(q.image) ?? null : null;
    if (q.image && !image) failed++;
    const optionImages = q.optionImages?.map((u) => (u ? stored.get(u) ?? null : null));
    return { ...q, image, ...(optionImages ? { optionImages } : {}) };
  });
  if (failed) warnings.push(`${failed} зургийг татаж чадсангүй.`);

  return { title, description, questions: out, warnings, sections: sectionCount, isQuiz, keyed };
}

/* ----------------------------- AI (streamed) ----------------------------- */

const LEVEL_GUIDE = `Түвшин (I–VIII), хөнгөнөөс хүнд рүү:
I (Мэдлэг) — нэр томьёо, баримт, тодорхойлолтыг сэргээн санах.
II (Мэдлэг) — ойлголтыг таних, ангилах, энгийн тайлбар.
III (Чадвар) — үзэгдэл, процессыг өөрийн үгээр тайлбарлах, жишээ гаргах.
IV (Чадвар) — зураг, схем, хүснэгт, график уншиж харьцуулах.
V (Чадвар) — шалтгаан-үр дагаврын холбоог задлан шинжлэх.
VI (Хэрэглээ) — мэдлэгээ шинэ нөхцөлд хэрэглэх, бодлого бодох (генетикийн бодлого, тооцоо г.м.).
VII (Хэрэглээ) — туршилт, өгөгдлийн үр дүнг дүгнэх, үнэлэх.
VIII (Хэрэглээ) — амьдралын бодит нөхцөл байдалд суурилсан цогц асуудал шийдэх, таамаглал дэвшүүлэх.`;

const CURRICULUM: Record<string, string> = {
  "6": "Амьд биеийн шинж; эс — амьдралын нэгж; микроскоп; амьд биеийн ангилал; ургамлын эрхтэн (үндэс, иш, навч, цэцэг); фотосинтез ба амьсгал; ургамлын үржил; хүнсний гинж ба экосистем.",
  "7": "Бактер, вирус, нэг эст; мөөг, хаг; ургамлын ангилал (замаг, хөвд, ойм, нүцгэн үрт, бүрхүүлт үрт); сээр нуруугүй амьтан; сээр нуруутан; амьтны зан төрх; Монгол орны ургамал, амьтан, Улаан ном.",
  "8": "Хүний бие: эд, эрхтэн тогтолцоо; хоол боловсруулах; амьсгал; цус ба цусны эргэлт, зүрх; ялгаруулах; арьс; тулгуур хөдөлгөөн; мэдрэл ба мэдрэхүй; дотоод шүүрэл; дархлаа; эрүүл амьдралын хэв маяг.",
  "9": "Эсийн бүтэц, үүрэг; эсийн хуваагдал (митоз, мейоз); үржил ба хөгжил; удамшил ба хувьсах чанар; Менделийн хуулиуд; хувьсал ба байгалийн шалгарал; экологи, популяци, экосистем; байгаль хамгаалал; биотехнологи.",
  "10": "Биомолекул (уураг, нүүрс ус, липид, нуклейн хүчил); фермент; эсийн мембран ба тээвэрлэлт; эсийн амьсгал; фотосинтез; ДНХ-ийн репликаци; уургийн нийлэгжилт (транскрипци, трансляци); эсийн мөчлөг.",
  "11": "Генетик: моногибрид, дигибрид, хүйстэй холбоотой удамшил, генийн харилцан үйлчлэл; мутаци; хүний генетик ба удамшлын өвчин; хувьслын онол, популяцийн генетик; экосистем дэх энергийн урсгал ба бодисын эргэлт.",
  "12": "ЭЕШ-ийн бүх агуулга: эсийн биологи; бодисын солилцоо (фотосинтез, эсийн амьсгал); генетик ба генетикийн бодлого; хувьсал; экологи; хүний анатоми, физиологи; ургамлын физиологи; биотехнологи, генийн инженерчлэл.",
};

function gradeContext(grade: string) {
  const g = CURRICULUM[grade] ? grade : "12";
  return `${g}-р анги. Монгол Улсын ерөнхий боловсролын сургуулийн Биологийн хичээлийн хөтөлбөрийн ${g}-р ангийн агуулга: ${CURRICULUM[g]}${g === "12" ? " (ЭЕШ-ийн жишгээр)" : ""}`;
}

type Block = Anthropic.Messages.ContentBlockParam;

// Streams the model's text to the browser; a failure is sent as a final "@@ERROR@@" line.
function streamAi(system: string, content: string | Block[], maxTokens: number, effort: Effort) {
  const enc = new TextEncoder();
  let stopped = false;
  const body = new ReadableStream<Uint8Array>({
    async start(controller) {
      controller.enqueue(enc.encode("\n"));
      const beat = setInterval(() => { try { controller.enqueue(enc.encode("\n")); } catch {} }, 15000);
      try {
        const stream = ai().messages.stream({
          model: AI_MODEL,
          max_tokens: maxTokens,
          output_config: { effort },
          system,
          messages: [{ role: "user", content }],
        });
        for await (const ev of stream) {
          if (stopped) { stream.abort(); break; }
          if (ev.type === "content_block_delta" && ev.delta.type === "text_delta") controller.enqueue(enc.encode(ev.delta.text));
        }
      } catch (err) {
        console.error("AI stream error:", err);
        const status = (err as { status?: number }).status;
        const msg = status === 429 ? "AI хэт ачаалалтай байна, хэсэг хүлээгээд дахин оролдоно уу." : "AI үйлчилгээ хариу өгсөнгүй.";
        try { controller.enqueue(enc.encode(`\n@@ERROR@@ ${msg}\n`)); } catch {}
      } finally {
        clearInterval(beat);
        try { controller.close(); } catch {}
      }
    },
    cancel() { stopped = true; },
  });
  return new Response(body, { headers: { "content-type": "text/plain; charset=utf-8", "cache-control": "no-store", "x-accel-buffering": "no" } });
}

const JSONL_RULES = `Output format: JSON Lines ONLY — exactly one compact JSON object per line, no markdown, no code fences, no commentary, no numbering outside JSON.`;

const QUESTION_SCHEMA = `Each question line:
{"n": <question number as printed in the document, or null>, "type": "mcq" | "multi" | "tf" | "fill" | "match", "prompt": "<question text>", "options": ["<choice text>", ...] (omit for fill), "answer": "<exact text of the correct option, or the short correct answer for fill>", "answers": ["<correct option text>", ...] (only for multi), "answerSource": "doc" | "ai", "points": <number or null>, "level": "I".."VIII", "skill": "Мэдлэг" | "Чадвар" | "Хэрэглээ", "image": <number of the [[IMG n]] picture that belongs to this question, or null>, "figure": {"page": <page number>, "box": [x0, y0, x1, y1]} or null}`;

export function aiParseExam(body: Record<string, unknown>) {
  const grade = String(body.grade || "12");
  const text = typeof body.text === "string" ? body.text.slice(0, 180000) : "";
  const pages = Array.isArray(body.pages) ? (body.pages as unknown[]).slice(0, 6) : [];
  const pageFrom = Number(body.pageFrom) || 1;
  if (!text.trim() && !pages.length) throw new ToolError("Файлаас текст олдсонгүй.");

  const system = `You are an expert Mongolian biology teacher and an exact document transcriber. You convert a teacher's exam (Mongolian Cyrillic, sometimes English) into structured questions for an online exam system.
Rules:
- Copy every question and every answer choice EXACTLY as written (same language, wording, spelling, numbers, chemical/genetic notation). Never translate, shorten, paraphrase or "fix" them. Keep line breaks inside a question as "\\n".
- Output EVERY question in the document, in order, none skipped and none invented. Ignore headers, instructions, student name/class fields and page numbers.
- Strip the choice letters/numbers ("A.", "Б)", "a)", "1)") from option texts. Option order must stay as in the document.
- True/false (Үнэн/Худал, Зөв/Буруу) → type "tf" with options exactly ["Үнэн","Худал"].
- Several correct choices ("бүх зөвийг сонго") → type "multi" with "answers".
- Short written answer / fill the blank (нөхөх) → type "fill"; "answer" = the expected short answer.
- Matching (холбох) tasks → one "match" question per left-hand item; prompt = the task + that item; options = all right-hand items.
- A question with sub-questions (а, б, в...) → one question per sub-question, the shared stem repeated at the start of each prompt.
- If text, a table or data belongs to a question (e.g. "Хүснэгтэд үзүүлснээр..."), include it in the prompt as text (tables as "col | col" rows).
- Correct answers: if the document marks or lists the answer (answer key, "Хариу", bold/underlined/marked choice, "Зөв хариулт") use it and set "answerSource":"doc". If the document gives no answer, solve the question yourself carefully as an expert and set "answerSource":"ai". "answer" must equal one of the options exactly (for mcq/tf/match).
- If an answer key appears on these pages but belongs to questions that are not on these pages, also output a line {"key": {"<n>": "<letter or answer>", ...}} with the key exactly as printed.
- "points": the points printed for the question, else null. "level": the level printed in the document if any, else estimate from the cognitive demand. "skill": I–II → "Мэдлэг", III–V → "Чадвар", VI–VIII → "Хэрэглээ".
- Pictures: in text, "[[IMG n]]" marks picture n; set "image": n on the question it belongs to (or null). On page images, if a question needs a figure/diagram/photo to be answered, set "figure" to the page number and the box of that figure only (not the question text) as [x0,y0,x1,y1] in 0–1000 coordinates of that page image (origin top-left); otherwise null.
- If the first question on these pages is the continuation of a question from an earlier page, output it with its number "n" and only the visible part.
${LEVEL_GUIDE}
${JSONL_RULES}
${QUESTION_SCHEMA}`;

  const content: Block[] = [];
  content.push({ type: "text", text: `Анги: ${gradeContext(grade)}` });
  if (pages.length) {
    pages.forEach((p, i) => {
      const page = p as { data?: string; text?: string };
      const data = String(page.data || "").replace(/^data:image\/\w+;base64,/, "");
      if (!data) return;
      content.push({ type: "text", text: `--- Page ${pageFrom + i} ---${page.text ? `\nText layer of this page (use it for exact wording; may be missing or out of order):\n${String(page.text).slice(0, 20000)}` : ""}` });
      content.push({ type: "image", source: { type: "base64", media_type: "image/jpeg", data } });
    });
    content.push({ type: "text", text: "Transcribe every question on these pages now." });
  } else {
    content.push({ type: "text", text: `Exam document text:\n<document>\n${text}\n</document>\nTranscribe every question now.` });
  }
  return streamAi(system, content, 64000, "high");
}

export type LoadImage = (url: string) => Promise<{ data: string; mimeType: string } | null>;

const SOLVE_IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/gif", "image/webp"]);
const MAX_SOLVE_IMAGES = 20;

// Finds correct answers. An answer key (Google Forms "View score" page or a key the teacher pasted) is used first;
// everything else is solved by the model, looking at each question's picture too.
export async function aiSolve(body: Record<string, unknown>, loadImage?: LoadImage) {
  const grade = String(body.grade || "12");
  const list = Array.isArray(body.questions) ? (body.questions as Record<string, unknown>[]).slice(0, 120) : [];
  if (!list.length) throw new ToolError("Асуулт алга.");
  const keyText = typeof body.keyText === "string" ? body.keyText.slice(0, 60000).trim() : "";
  const questions = list.map((q, i) => ({
    i: Number.isInteger(q.i) ? (q.i as number) : i,
    n: i + 1,
    type: String(q.type || "mcq"),
    prompt: String(q.prompt || "").slice(0, 4000),
    options: Array.isArray(q.options) ? (q.options as unknown[]).map((o) => String(o).slice(0, 500)) : undefined,
    image: typeof q.image === "string" ? q.image : null,
    optionImages: Array.isArray(q.optionImages) ? (q.optionImages as unknown[]).map((u) => (typeof u === "string" ? u : null)) : null,
  }));

  const content: Block[] = [{ type: "text", text: `Анги: ${gradeContext(grade)}` }];
  if (keyText) content.push({ type: "text", text: `Answer key provided by the teacher (authoritative when it covers a question):\n<key>\n${keyText}\n</key>` });
  let imageCount = 0;
  for (const q of questions) {
    const { image, optionImages, ...rest } = q;
    content.push({ type: "text", text: `Question ${JSON.stringify(rest)}` });
    if (!loadImage) continue;
    const pics: { url: string; label: string }[] = [];
    if (image) pics.push({ url: image, label: `Picture of question i=${q.i}` });
    (optionImages || []).forEach((u, k) => u && pics.push({ url: u, label: `Picture of option ${k + 1} ("${q.options?.[k] ?? ""}") of question i=${q.i}` }));
    for (const pic of pics) {
      if (imageCount >= MAX_SOLVE_IMAGES) break;
      const img = await loadImage(pic.url).catch(() => null);
      if (!img || !SOLVE_IMAGE_TYPES.has(img.mimeType)) continue;
      imageCount++;
      content.push({ type: "text", text: pic.label + ":" });
      content.push({ type: "image", source: { type: "base64", media_type: img.mimeType as "image/png", data: img.data } });
    }
  }
  content.push({ type: "text", text: "Answer every question now." });

  const system = `You are an expert Mongolian biology teacher. For each exam question give the correct answer (all correct answers for "multi"), scientifically accurate, and classify its level and skill.
- If the answer key covers a question, use it and set "source":"key". The key may list answers by question number "n" (1, 2, ...), by letter (Cyrillic letters follow Mongolian order: А=1st, Б=2nd, В=3rd, Г=4th, Д=5th option; Latin letters: A=1st, B=2nd, C=3rd, D=4th, E=5th — a Cyrillic "В" is the THIRD option, never the second), by option text, or be the text of a Google Forms results page that marks correct answers ("Correct answer", "Зөв хариулт", ✓). Match it to the right question by number or wording. Always follow the key even if you think it is wrong; in that case set "confidence":"low" and say in "explanation" that the key may be wrong and why.
- Otherwise solve the question yourself step by step in your reasoning (use its picture if one is given; for genetics/calculations work it out) and set "source":"ai".
- "confidence": "high" if you are sure, "low" if the question is ambiguous, depends on something missing, or you are not sure.
${LEVEL_GUIDE}
${JSONL_RULES}
One line per question: {"i": <same i>, "answer": "<exact text of the correct option, or short correct answer for fill>", "answers": ["..."] (only for multi), "source": "key" | "ai", "confidence": "high" | "low", "level": "I".."VIII", "skill": "Мэдлэг" | "Чадвар" | "Хэрэглээ", "explanation": "<one short sentence in Mongolian why>"}
For questions with options, "answer" must be copied exactly from the options.`;
  return streamAi(system, content, 64000, "high");
}

/* Reads a Google Forms "View score" (results) page as plain text, for use as an answer key. */
export async function fetchFormScorePage(rawUrl: string) {
  let u: URL;
  try {
    u = new URL(rawUrl.trim());
  } catch {
    throw new ToolError("Хариултын хуудасны холбоос буруу байна.");
  }
  if (u.protocol !== "https:" || !FORM_HOSTS.has(u.hostname) || (u.hostname === "docs.google.com" && !/^\/forms\//.test(u.pathname))) {
    throw new ToolError("Хариултын холбоос нь Google Form-ын \"View score / Оноо харах\" хуудас байх ёстой.");
  }
  const { html } = await formFetch(withEnglish(u.toString()));
  const text = decodeEntities(
    html
      .replace(/<script[\s\S]*?<\/script>|<style[\s\S]*?<\/style>/gi, " ")
      .replace(/<(br|\/div|\/p|\/li|\/span|\/label)[^>]*>/gi, "\n")
      .replace(/<img[^>]*aria-label="([^"]*)"[^>]*>/gi, " [$1] ")
      .replace(/<[^>]+>/g, " "),
  )
    .replace(/[ \t]+/g, " ")
    .replace(/\n\s*\n+/g, "\n")
    .trim();
  if (!/correct|зөв/i.test(text)) {
    throw new ToolError("Энэ хуудаснаас зөв хариулт олдсонгүй. Form-ын тохиргоонд \"Correct answers / Зөв хариулт\"-ыг харуулахаар тохируулсан эсэхийг шалгана уу.", 422);
  }
  return text.slice(0, 60000);
}

export function aiGenerateExam(body: Record<string, unknown>) {
  const grade = String(body.grade || "12");
  const topic = String(body.topic || "").slice(0, 500) || "Биологийн цогц шалгалт";
  const plan = (Array.isArray(body.plan) ? body.plan : []) as { level?: string; count?: number }[];
  const levels = plan.filter((p) => /^(I|II|III|IV|V|VI|VII|VIII)$/.test(String(p.level)) && Number(p.count) > 0).map((p) => ({ level: String(p.level), count: Math.min(40, Number(p.count)) }));
  if (!levels.length) throw new ToolError("Даалгаврын төлөвлөгөө буруу байна.");
  const total = levels.reduce((a, b) => a + b.count, 0);
  const avoid = Array.isArray(body.avoid) ? (body.avoid as unknown[]).slice(0, 150).map((x) => String(x).slice(0, 160)) : [];
  const system = `You are an expert Mongolian biology teacher and assessment designer writing exam tasks for Mongolian secondary schools, strictly aligned with the national biology curriculum (ЕБС-ийн Биологийн хөтөлбөр) for the given grade.
Write in correct Mongolian Cyrillic with correct scientific terminology. Every task must be scientifically accurate, unambiguous, have exactly one correct answer (except "multi"), plausible distractors of similar length, and be different from every other task (different concept or different skill — no repeats or near-duplicates).
Task types to mix: "mcq" (4 options), "tf" (options exactly ["Үнэн","Худал"]), "fill" (short one/two-word answer), "match" (a pair to match: prompt names one item, 4 options), "multi" (4–5 options, 2–3 correct, prompt says "Бүх зөв хариултыг сонгоно уу").
Higher levels (V–VIII) must contain a stimulus in the prompt: a short scenario, experiment description, data table written as "col | col" rows, a cross / pedigree description, or a real-life health/ecology situation in Mongolia. Lower levels test core knowledge.
Do not put the answer or level label inside the prompt. No images.
${LEVEL_GUIDE}
${JSONL_RULES}
One line per task: {"level": "I".."VIII", "skill": "Мэдлэг" | "Чадвар" | "Хэрэглээ", "type": "mcq"|"tf"|"fill"|"match"|"multi", "topic": "<sub-topic>", "prompt": "...", "options": [...] (omit for fill), "answer": "<exact correct option text or short answer>", "answers": [...] (only multi), "explanation": "<1–2 sentences in Mongolian explaining the correct answer>"}`;
  const user = `Анги: ${gradeContext(grade)}
Сэдэв / бүлэг: ${topic}
Write exactly ${total} tasks on this topic for this grade, in this order: ${levels.map((l) => `${l.count} × level ${l.level}`).join(", ")}.
Cover different sub-topics and skills of the topic as broadly as the curriculum allows.${avoid.length ? `\nThese tasks already exist — do NOT repeat them or their idea:\n- ${avoid.join("\n- ")}` : ""}`;
  return streamAi(system, user, Math.min(64000, 8000 + total * 600), "high");
}

export function aiLesson(body: Record<string, unknown>) {
  const grade = String(body.grade || "12");
  const topic = String(body.topic || "").slice(0, 500) || "Эсийн биологи";
  const kind = String(body.kind || "lesson");
  const kindText: Record<string, string> = {
    lesson: `ХИЧЭЭЛИЙН ТӨЛӨВЛӨГӨӨ ба ХИЧЭЭЛИЙН АГУУЛГА. Бүтэц:
1. Хичээлийн нэр, анги, цаг (40 мин)
2. Хөтөлбөрийн уялдаа ба суралцахуйн зорилт
3. Зорилт: Мэдлэг / Чадвар / Хэрэглээ (тус бүр 2–3)
4. Гол ойлголт, нэр томьёо (тайлбартай)
5. Хичээлийн дэлгэрэнгүй агуулга (сурагчид уншиж ойлгохуйц, жишээтэй, Монгол орны жишээ оруулсан)
6. Хичээлийн явц: Эхлэл / Өрнөл / Төгсгөл — минут, багшийн ба сурагчийн үйл ажиллагаа
7. I–VIII түвшний ялгаатай даалгавар — түвшин бүрт 1 даалгавар (Мэдлэг I–II, Чадвар III–V, Хэрэглээ VI–VIII), зөв хариулттай
8. Үнэлгээний шалгуур
9. Гэрийн даалгавар`,
    video: `ВИДЕО ХИЧЭЭЛИЙН СЦЕНАРИ (8–12 минут). Бүтэц: зорилт (Мэдлэг/Чадвар/Хэрэглээ); хэсэг бүр минутын хуваарьтай (дэлгэцэнд үзүүлэх зураг/анимаци, хөтлөгчийн хэлэх үг); гол нэр томьёо; видеоны дунд ба төгсгөлд асуух I–VIII түвшний ялгаатай асуулт (зөв хариулттай).`,
    lab3d: `3D ЛАБОРАТОРИ ба БАТАТГАХ ТОГЛООМЫН ТӨЛӨВЛӨГӨӨ. Бүтэц: зорилт (Мэдлэг/Чадвар/Хэрэглээ); шаардлагатай 3D загвар/симуляци; туршилтын алхам бүр; ажиглалтын хүснэгт; аюулгүй ажиллагаа; бататгах тоглоомын дүрэм ба даалгаврууд; I–VIII түвшний ялгаатай асуулт (зөв хариулттай).`,
  };
  const system = `You are an expert Mongolian biology teacher and curriculum designer. Write in correct Mongolian Cyrillic, scientifically accurate, strictly aligned with the national biology curriculum (ЕБС-ийн Биологийн хөтөлбөр) content and depth for the given grade — not above or below the grade level.
Format: plain text with numbered section headings in CAPITAL letters and "-" bullets. No markdown symbols (#, *, **), no tables in markdown syntax.
${LEVEL_GUIDE}`;
  return streamAi(system, `Анги: ${gradeContext(grade)}\nСэдэв: ${topic}\nБичих зүйл: ${kindText[kind] || kindText.lesson}`, 32000, "medium");
}

/* ----------------------- fill-in answers: graded by meaning ----------------------- */

// Latin letters that look like Cyrillic ones (typed on the wrong keyboard) and spelling variants.
const LOOKALIKE: Record<string, string> = { a: "а", e: "е", o: "о", p: "р", c: "с", x: "х", y: "у", k: "к", m: "м", t: "т", h: "н", b: "в" };

function normFill(v: string) {
  return String(v ?? "")
    .toLowerCase()
    .normalize("NFC")
    .replace(/ё/g, "е")
    .replace(/[“”"'`«».,;:!?()\[\]{}]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function toCyr(v: string) {
  // Only words that already contain Cyrillic letters are converted (so "ATP", "DNA" stay Latin).
  return v.split(" ").map((w) => (/[а-яөү]/.test(w) ? Array.from(w, (ch) => LOOKALIKE[ch] ?? ch).join("") : w)).join(" ");
}

function editDistance(a: string, b: string) {
  if (a === b) return 0;
  const prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let diag = prev[0];
    prev[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const tmp = prev[j];
      prev[j] = Math.min(prev[j] + 1, prev[j - 1] + 1, diag + (a[i - 1] === b[j - 1] ? 0 : 1));
      diag = tmp;
    }
  }
  return prev[b.length];
}

// Small typos are allowed: 1 letter in short words, ~20% in longer ones.
function closeEnough(a: string, b: string) {
  const len = Math.max(a.length, b.length);
  if (len <= 3) return a === b;
  return editDistance(a, b) <= (len <= 6 ? 1 : Math.floor(len * 0.2));
}

/*
 * Rule-based check used before asking AI: the key may hold alternatives ("хлоропласт / хлорофилл",
 * "a; b"), word order and punctuation do not matter, small spelling mistakes are accepted,
 * and an answer that contains the whole key (e.g. "энэ нь митохондри") counts.
 */
export function fuzzyFillMatch(given: string, key: string) {
  const g = toCyr(normFill(given));
  if (!g) return false;
  const alts = String(key ?? "").split(/\s*(?:\/|;|\|| эсвэл | буюу )\s*/i).map((k) => toCyr(normFill(k))).filter(Boolean);
  for (const k of alts) {
    if (g === k) return true;
    if (/^-?\d+([.,]\d+)?$/.test(k)) {
      if (Number(g.replace(",", ".")) === Number(k.replace(",", "."))) return true;
      continue;
    }
    if (closeEnough(g, k)) return true;
    const gw = g.split(" ");
    const kw = k.split(" ");
    if (kw.length > 1 && gw.length === kw.length && [...kw].sort().join(" ") === [...gw].sort().join(" ")) return true;
    // Every word of the key appears (with small typos allowed) in the answer, and the answer is not much longer.
    if (gw.length <= kw.length + 3 && kw.every((w) => gw.some((x) => closeEnough(x, w)))) return true;
  }
  return false;
}

/*
 * Answers that do not match the key word for word are judged by meaning by the model:
 * a synonym, another correct name of the same thing, or a correct paraphrase is accepted;
 * a different concept, a too-general answer or a wrong one is not.
 */
export async function aiCheckFill(grade: string, items: { qid: string; prompt: string; answer: string; given: string }[]) {
  const system = `You are a fair, precise Mongolian biology teacher grading fill-in-the-blank answers of ${gradeContext(grade)}.
For each item decide whether the student's answer means the same as the correct answer in the context of the question.
Accept: synonyms, the Latin/international or Mongolian name of the same term, singular/plural or case-ending differences, small spelling mistakes, correct answers phrased in other words, extra words that do not change the meaning.
Reject: a different term or concept, an answer that is too general or only partly correct, contradictory or several guesses, an empty or meaningless answer.
${JSONL_RULES}
One line per item: {"qid": "<same qid>", "correct": true | false, "note": "<very short reason in Mongolian>"}`;
  const text = items.map((it) => JSON.stringify(it)).join("\n");
  const res = await ai().messages.create({
    model: AI_MODEL,
    max_tokens: 4000 + items.length * 120,
    output_config: { effort: "low" },
    system,
    messages: [{ role: "user", content: `Items:\n${text}\nGrade every item now.` }],
  });
  const out = new Map<string, { correct: boolean; note: string }>();
  for (const block of res.content) {
    if (block.type !== "text") continue;
    for (const line of block.text.split("\n")) {
      const m = line.match(/\{.*\}/);
      if (!m) continue;
      try {
        const o = JSON.parse(m[0]);
        if (typeof o.qid === "string" && typeof o.correct === "boolean") out.set(o.qid, { correct: o.correct, note: String(o.note || "").slice(0, 200) });
      } catch {}
    }
  }
  return out;
}
