# מסמך אפיון, אסטרטגיה וכיסוי בדיקות (STP / STD) — SubBuild Studio

> [!NOTE]
> מסמך זה משמש כ**מפרט בדיקות מערכתי (Software Test Plan & Description)** עבור פרויקט **SubBuild Studio** (נכון לענף `feat/pgs-subtitle-ocr`). המסמך מפרט לפי נושאים וסעיפים **מה נבדק**, **איך בדיוק הבדיקה ממומשת** (כולל Fakes, בידוד DB, קליפי FFmpeg סינתטיים, צילומי DOM ו־Black-Box API), ו**תנאי הקבלה (Pass Criteria)** בכל שכבות המערכת.

---

## 1. תקציר מנהלים וארכיטקטורת פירמידת הבדיקות

**SubBuild Studio** משלבת שרת מקומי (FastAPI + SQLite/SQLModel), צנרת עיבוד וידאו ואודיו מקומית (FFmpeg, Faster-Whisper, WhisperX, Demucs, WeSpeaker ONNX, Silero VAD), קריאות AI מול מספר ספקים (Google Gemini, OpenAI, Anthropic, Ollama), ממשק React + TypeScript עשיר בזמן אמת (WebSocket + Virtual Scroll), ושכבת Desktop (pywebview / tray / AppImage / Auto-Updater).

כדי למנוע תלות ברשת, עלויות API, פלאקיות של GPU או פגיעה בנתוני המשתמש האמיתיים, הבדיקות בנויות כ**פירמידה היברידית בת 5 שכבות**:

```mermaid
flowchart TD
    L5["שכבה 5: Black-Box UI E2E<br/>Java 21 + Selenium 4 POM (Chrome/Chromium/Edge)<br/>אימות מקצה-לקצה של הדפדפן מול השרת וה-dist הבנוי"]
    L4["שכבה 4: Black-Box API & Security Contracts<br/>Java 21 + RestAssured<br/>אימות HTTP חיצוני: אימות Token, CSRF, שגיאות 400/401/403/404/409/422"]
    L3["שכבה 3: Frontend Unit, Component & Store<br/>Vitest + React Testing Library (156 טסטים ב-29 קבצים) + oxlint + tsc -b"]
    L2["שכבה 2: Backend API, Pipeline & Security<br/>Pytest (536 טסטים: 215 API + 236 Pipeline + 85 Security)<br/>FastAPI TestClient, SQLite מבודד, AI Fakes, קליפי FFmpeg אמיתיים"]
    L1["שכבה 1: Pure Unit & Domain Rules<br/>Pytest (403 טסטים ב-38 קבצים)<br/>לוגיקה טהורה ללא DB וללא I/O של FFmpeg"]

    L5 --> L4 --> L3 --> L2 --> L1
```

### 1.1 מצאי הבדיקות הכולל במערכת

| שכבה / כלי | מיקום | כמות קבצים | כמות בדיקות | אופן ההרצה |
|---|---|---:|---:|---|
| **Pytest — Unit** (`-m unit`) | [backend/tests/unit](../backend/tests/unit) | 38 | **403** | בתוך תהליך Python, מהיר ודטרמיניסטי ללא DB/FFmpeg |
| **Pytest — API** (`-m api`) | [backend/tests/api](../backend/tests/api) | 25 | **215** | `TestClient(app)` מול SQLite זמני |
| **Pytest — Pipeline** (`-m pipeline`) | [backend/tests/pipeline](../backend/tests/pipeline) | 17 | **236** | הרצת Pipeline/Stages עם מודלי Fake + קליפי FFmpeg אמיתיים |
| **Pytest — Security** (`-m security`) | [backend/tests/security](../backend/tests/security) | 7 | **85** | בדיקות הרשאות, CSRF, כותרות, SSFR/UNC, העלאות ו־Redaction |
| **סה"כ Backend Pytest** | [backend/tests](../backend/tests) | **87** | **939** | מתוכם **56** מסומנים גם כ־`@pytest.mark.smoke` |
| **Frontend — Vitest + RTL + Static** | [frontend/src/__tests__](../frontend/src/__tests__) | **29** | **156** | סביבת `jsdom`, + בדיקות סטטיות `oxlint` ו־`tsc -b` + `vite build` |
| **Java Black-Box QA (Maven)** | [qa-automation-java/src/test/java](../qa-automation-java/src/test/java) | **7 מחלקות בדיקה** | **35 מתודות** (53 הרצות baseline ב־CI + 2 הרצות רגרסיה חדשות) | שרת `uvicorn` מבודד + `RestAssured` + `Selenium 4` |

### 1.2 עקרונות הבידוד והתשתית ([conftest.py](../backend/tests/conftest.py))
לפני ייבוא כל מודול מתוך `app.*`, התשתית מוודאת שאף בדיקה לא נוגעת ב־`storage/subbuild.db` או במפתחות האמיתיים של המשתמש:
1. **ספריית אחסון זמנית (`_TEST_STORAGE`):** `STORAGE_DIR` ו־`DATABASE_URL` מופנים לתיקיית `tempfile.mkdtemp(prefix="subbuild_test_")` ונמחקים בסיום הריצה ב־`pytest_sessionfinish`.
2. **נטרול רקע חיצוני:** `GEMINI_API_KEY=""`, `SUBBUILD_OFFLINE_DISCOVERY="1"`, `SUBBUILD_DISABLE_WATCH="1"` (שירות ה־Watch Folders נבדק בצורה יזומה בלבד).
3. **הזרקת אימות אוטומטית עם יכולת עקיפה:** `SUBBUILD_TOKEN="test-session-token"` מוזרק אוטומטית לכל `TestClient` דרך עטיפת `TestClient.__init__`, אך בדיקות האבטחה שולחות בכוונה `headers={"X-SubBuild-Token": ""}` כדי לאמת חסימת `401`.
4. **תיוג אוטומטי לפי מיקום וסוג:** `pytest_collection_modifyitems` מוסיפה אוטומטית markers לפי תיקייה (`unit`/`api`/`pipeline`/`security`), מסמנת הכול כ־`regression`, מסמנת קבצי קריטיים כ־`smoke`, ומאתרת תלות ב־`ffmpeg` (`@pytest.mark.ffmpeg`).
5. **תשתיות Fake ו־Builders משותפות ([fixtures](../backend/tests/fixtures)):** `FakeTranslator`, `SlowTranscriber`, ופונקציות עזר ליצירת Jobs וסגמנטים ב־SQLite.

---

## 2. נושא 1 — אבטחת מידע, הרשאות ו־Trust Boundaries

חבילת האבטחה בודקת מודל **Local-First Hostile-Browser**: למרות שהשרת מאזין מקומית על `127.0.0.1`, הדפדפן הפתוח של המשתמש עלול להריץ קוד צד ג' או לשלוח בקשות מאתרים עוינים, וכן לייבא קבצי `.subbuild` או נתיבים שמקורם בצד שלישי.

| תת-נושא | מה נבדק (Scope & Threat) | איך בדיוק מתבצעת הבדיקה | קבצי בדיקה |
|---|---|---|---|
| **אימות Session Token ו־Cookie Bootstrap** | כל endpoint רגיש (למעט `/api/health`) חייב לדחות בקשה ללא טוקן; `GET /?token=...` חייב להחזיר Cookie מסוג `HttpOnly` עם שם ייחודי לפורט ולבצע Redirect נקי ללא הטוקן ב־URL; WebSocket ללא טוקן נדחה ב־`1008`; השוואת טוקנים חסינה ל־timing attacks (`hmac.compare_digest`); הסרת `SUBBUILD_TOKEN` מ־`os.environ` של תהליכי־בן. | שליחת בקשות `GET/POST` בלי כותרת `X-SubBuild-Token` ובדיקת סטטוס `401`; ניווט ל־`/?token=...` ול־`/api/auth/bootstrap` דרך פרוקסי הפיתוח ובדיקת `Set-Cookie` (`HttpOnly`) וניקוי פרמטר ה־`token`; שליחת טוקן שגוי ואימות אי־יצירת cookie; ניסיון פתיחת `WS` בלי טוקן. | [test_session_auth.py](../backend/tests/security/test_session_auth.py) (12 טסטים), [SystemAndSecurityApiTest.java](../qa-automation-java/src/test/java/com/subbuild/qa/tests/api/SystemAndSecurityApiTest.java) |
| **הגנת CSRF, Origin, Fetch-Metadata ו־Host Header** | CORS לבדו אינו חוסם טפסים או `POST` ללא גוף מדף חיצוני. נבדק שכל פעולה משנת־מצב (`POST/PUT/PATCH/DELETE`) וכל לחיצת־יד ב־`WebSocket` מותרות רק ממקור מהימן (`cors_origins` / same-origin), וש־`Origin: null`, בקשות `Sec-Fetch-Site: cross-site` ללא Origin, ו־`Host` זר (מניעת DNS Rebinding) נדחים ב־`403`/`400`. ב־dev mode בלבד מותרים origins של Vite. | הזרקת כותרות `Origin: https://evil.example`, `Origin: null`, `Sec-Fetch-Site: cross-site`, העלאת multipart צולבת אתרים, Undo/Save-next-to-video חוצי־אתר (`test_cross_site_undo_is_blocked`, `test_cross_site_request_is_blocked`), כותרת `Host: evil.local`, ובדיקת preflight (`OPTIONS`) תקין. | [test_request_guard.py](../backend/tests/security/test_request_guard.py) (17 טסטים), [test_edit_history.py](../backend/tests/api/test_edit_history.py), [test_save_next_to_video.py](../backend/tests/api/test_save_next_to_video.py) |
| **Anti-Framing וכותרות אבטחה (CSP / Headers)** | הגנה מפני Clickjacking, הטמעה ב־`<iframe>`, ו־MIME sniffing בכל תשובה של ה־API — **כולל תשובות שגיאה (`4xx`)**. | בדיקת תגובות `200`, `401` ו־`404` ואימות קיום הכותרות `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy` ו־`Content-Security-Policy` עם `frame-ancestors 'none'`. | [test_security_headers.py](../backend/tests/security/test_security_headers.py) (2 טסטים) |
| **חסימת UNC / נתיבי רשת ומניעת דליפת NTLM** | נתיבי רשת (`\\server\share\vid.mp4`, `//host/share`, `smb://`, `file://`, כוננים מרוחקים) עלולים לגרום ל־Windows לבצע handshake אוטומטי ולדלוף NTLM hash — עוד בזמן קריאת `stat()` / `is_file()`. | שימוש ב־`monkeypatch` על `Path.exists` / `Path.is_file` כדי לוודא סירוב מוחלט (`400`) **לפני שמתבצעת גישה כלשהי לדיסק**, הן ב־`/api/media/probe-path`, הן ב־`/api/media/stream/{id}`, והן ב־`save-next-to-video`. אימות שנתיב לוקאלי ארוך (`\\?\...` מבוסס כונן) תקין, ושנתיב לא-מדיה לא חושף האם הקובץ קיים בדיסק. | [test_session_auth.py](../backend/tests/security/test_session_auth.py), [test_security_audit_fixes.py](../backend/tests/security/test_security_audit_fixes.py), [RegressionApiTest.java](../qa-automation-java/src/test/java/com/subbuild/qa/tests/api/RegressionApiTest.java) |
| **FFmpeg Command Safety & AST Audit** | מניעת SSRF דרך פלייליסטים מזויפים (`HLS`/`M3U8` בתוך `.mp4`) ומניעת שכחת דגלי אבטחה בכל קריאת `ffmpeg`/`ffprobe` בקוד. | **ניתוח סטטי באמצעות `ast` של Python** הסורק את כל קוד השרת ומוודא שאין אף דגל `-i` שנבנה ללא `-protocol_whitelist file` ו־`safe_ffmpeg_input()` לפניו; בדיקות אינטגרציה עם קובץ `.mp4` שמכיל טקסט פלייליסט `#EXTM3U` שנדחה. | [test_ffmpeg_safety.py](../backend/tests/security/test_ffmpeg_safety.py) (5 טסטים) |
| **Upload Limits & Filename Sanitization** | מניעת מילוי דיסק או העלאת קבצים ענקיים לפני כתיבת גוף הבקשה לדיסק, וחסימת שמות התקנים שמורים של Windows (`CON`, `NUL`, `PRN`, `COM1`) ו־Path Traversal. | בקשת העלאה עם כותרת `Content-Length` חריגה או חסרה שנדחית עוד לפני `read()`; סימולציית דיסק כמעט מלא (`disk_usage`); בדיקות `safe_basename` ו־`defuse_reserved` השומר סיומת קובץ אך מנטרל שמות שמורים ומבצע truncation לפני `.strip()`. | [test_upload_limits.py](../backend/tests/security/test_upload_limits.py) (5 טסטים), [test_review_fixes_unit.py](../backend/tests/unit/test_review_fixes_unit.py) (19 טסטים) |
| **הצפנת מפתחות (DPAPI Vault), קבצים אטומיים ומיגרציה מ־`.env`** | מפתחות AI לא נשמרים כטקסט גלוי במערכת הקבצים, נכתבים בהרשאות בעלים בלבד (`0600`) ובכתיבה אטומית (קובץ זמני + החלפה), קובץ פגום שומר גיבוי לשחזור, ומפתח `GEMINI_API_KEY` מועבר אוטומטית מ־`.env` לכספת רק לאחר אימות קריאה חוזרת. | בדיקות הדמיית כשל באמצע כתיבה (הקובץ הקודם נשאר שלם), הצפנה ופענוח Windows DPAPI (עם סימולציית חשבון משתמש אחר ואי-זמינות DPAPI), ומעבר אטומי של `.env` לכספת תוך עדכון שלבי ההגדרות (`env:google`). | [test_atomic_files_and_vault.py](../backend/tests/unit/test_atomic_files_and_vault.py) (5 טסטים), [test_vault_encryption.py](../backend/tests/unit/test_vault_encryption.py) (5 טסטים), [test_env_key_migration.py](../backend/tests/unit/test_env_key_migration.py) (9 טסטים) |
| **URL SSRF, Origin Swap, Log Redaction & Trust Boundaries נוספים** | בדיקת חבילת ממצאי ה־Security Audit האחרון: חסימת מטא־דאטה (`169.254.x.x`), IP לא חוקיים ו־embedded credentials ב־`base_url` של ספק מותאם אישית; דרישת הזנת מפתח מחדש כשמשנים Origin על מפתח קיים; סינון מפתחות, טוקנים, מיילים ושם המשתמש מלוגים ודיאגנוסטיקה (`diagnostics.redact`); ניקוי `CR/LF/NUL` מ־`Content-Disposition`; הגנה מפני **Zlib Bomb** בייבוא `.subbuild` (מגבלת `MAX_SNAPSHOT_BYTES = 8MB`, `16MB` סה"כ); בדיקות ReDoS בחיפוש טקסט וקישורי `https:` בלבד בדיאלוג עדכונים. | בדיקות יחידה ו־API עם URLs זדוניים, payload דחוס מנופח (Zlib bomb) בקובץ `.subbuild`, לוגים מלאי סודות (`AIza...`, `sk-...`, `Bearer ...`, נתיבי `C:\Users\Alice\...`), ו־regex עם nested quantifiers (`(a+)+`) בצד הלקוח. | [test_diagnostics.py](../backend/tests/security/test_diagnostics.py) (4 טסטים), [test_security_audit_fixes.py](../backend/tests/security/test_security_audit_fixes.py) (10 טסטים), [audit_fixes.test.tsx](../frontend/src/__tests__/audit_fixes.test.tsx) (6 טסטים) |

---

## 3. נושא 2 — צנרת המדיה, האודיו והתמלול (Media, Audio & Transcription)

בדיקות אלו מוודאות שההמרה מאודיו/וידאו גולמי לכתוביות מתוזמנות מדויקת, חסינה להזיות Whisper ולעומסי זיכרון, ואינה משבשת קלט אמיתי.

### 3.1 מיפוי אודיו חכם, בידוד שירה ומנועי תמלול
- **Smart Audio Map (`test_smart_audio_and_cost_optimizations.py`):** זיהוי אוטומטי של חלונות קשר/רדיו (`comms`) ולחישות מתוך סריקת FFT, חזרה נקייה למצב `off`, ואי־הזרקת מילות קשר צבאיות במצב `auto` תוך שמירת ה־WAV הגולמי עבור ה־Diarization.
- **Demucs Vocal Isolation ו־WhisperX (`test_vocal_isolation_and_whisperx.py`, 9 טסטים):**
  - **מה נבדק:** תזמון שלב בידוד השירה באורכסטרטור רק כשהאופציה מופעלת, עיבוד chunked עם שמירה ב־cache וניקוי VRAM גם בעת שגיאה, fallback חלק ל־Faster-Whisper כש־WhisperX חסר, ותאימות `torchaudio` 2.11 (`ensure_torchaudio_compat`).
  - **איך נבדק:** Mock של מודול `whisperx` (Steps A/B/C), אימות ש־`gap_recovery` מדלג אוטומטית על שלב ההשלמה כאשר רץ WhisperX על ערוץ מבודד, ובדיקת שלמות קריאות שחרור זיכרון CUDA.

### 3.2 בקרת איכות תמלול, סינון הזיות ואיחוד שברי משפטים
- **Faster-Whisper Worker & Cancellation (`test_whisper_provider.py`, 4 טסטים):** הזרמת סגמנטים בזמן אמת ל־async queue מתוך thread נפרד, עצירה מיידית על `cancel_flag`, ו־fallback ממצב `batched` ל־`sequential` בעת שגיאת CUDA Out-Of-Memory.
- **סינון הזיות Prompt-Echo ולופים (`test_prompt_echo_filter.py`, 4 טסטים — חדש):**
  - **מה נבדק:** הסרת תגיות עונה/פרק (`S01E06`, `1x06`, `Episode 06`) מתוך `derive_title_prompt` מבלי למחוק שנות סרטים (`(2026)`), זיהוי וסינון הדים של `initial_prompt` (כולל חזרות כפולות עם תגיות) ולולאות של ביטויים בני 2+ מילים (x3 ברצף), תוך שמירה מלאה על דיאלוג טבעי (`"Go, go, go!"`, `"Wait a second, wait a second."`).
  - **איך נבדק:** יחידה + הרצת `FasterWhisperTranscriber.transcribe` עם Fake model המדמה פליטת הד מדויק של שם הפרק ושל שורת ההזיה `"S01E06 Basketball Blues..."` לצד שורת דיאלוג אמיתית.
- **סינון Watermarks, פיסוק סרק ו־Interjections (`test_job_320de88c99_regressions.py`):**
  - בדיקה שסימני מים (`© BF-WATCH`, `OpenSubtitles`) ופיסוק ריק (`.`, `...`) נחסמים בכל הסרט, בעוד ביטויי סיום (`"Thanks for watching"`) מסוננים רק בחלון הסיום האחרון של הסרט (`in_outro_window`), ומשפטים אמיתיים באמצע סרט שמכילים פעלים כמו `"ripped from my arms"` או `"transcribed by a monk"` אינם נפגעים.
- **סגמנטציה, תיקון שברים ויישור התחלות (Refine, Gap Recovery & Word Snap):**
  - [test_refine_stage.py](../backend/tests/unit/test_refine_stage.py) (9 טסטים) ו־[test_refine_quality.py](../backend/tests/unit/test_refine_quality.py) (10 טסטים): איחוד שברים חצויים, משיכת מילים יתומות על פני הפסקה, הגבלת אורך/שורות, מניעת חפיפה בין סגמנטים, וכיווץ מילים מתוחות על שקט.
  - [test_gap_recovery.py](../backend/tests/pipeline/test_gap_recovery.py) (13 טסטים): מציאת פערי אודיו לא מכוסים (לפי חותמות מילים ולא רק גבולות סגמנט), מדידת עוצמת קול בדציבלים, קריטריוני סירוב (`low confidence`, `no_speech`, `repetitive`, `echo of the prompt words`, שכפול שכן), ושמירה על צעקות פקודה קצרות תחת רעש; כולל טסט עם **קובץ וידאו FFmpeg אמיתי** (`test_recovered_lines_reach_the_subtitles`).
  - [test_word_snap.py](../backend/tests/pipeline/test_word_snap.py) (10 טסטים): הצמדת תחילת מילה ש־Whisper הצמיד להפסקה שמעליה לתחילת הדיבור ב־VAD (מבלי להזיז אחורה או לפגוע בדיבור שה־VAD פספס).

### 3.3 טקסט על המסך (OCR), כתוביות Blu-ray PGS מוטמעות, כתוביות סיום, שפה זרה, הטמעות וסנכרון קיים
- **OCR לכתוביות Blu-ray PGS מוטמעות (`.sup`) ופולבק ל־Video Frame OCR ([test_pgs_ocr.py](../backend/tests/unit/test_pgs_ocr.py), 4 טסטים — חדש):**
  - פרסור בינארי טהור ב־Python של חבילות `.sup` (`PG` header, קצב שעון `90kHz`, סגמנטי `PCS`/`WDS`/`PDS`/`ODS` עם קידוד RLE, פענוח פלטות BT.709 YCbCr→RGBA, דגל `Forced` `0x40`, וסגירת זמן תצוגה ע"י Display Set מנקה).
  - איחוד פריימי Fade-in / Fade-out רצופים באמצעות חתימת אטימות מנורמלת לשמירת תמונת שיא האטימות (`peak alpha`) על רקע כהה מרופד (`18px`), ומיזוג כפילויות Post-OCR עם פער `< 200ms`.
  - בניית Contact Sheet אנכי ממוספר (`[001]`, `[002]`, ...) עם אימות JSON קשיח ופיצול רקורסיבי לחצאים (`split-in-half retry`) כשחסר אינדקס כך שאף חותמת זמן לא אובדת.
  - ניתוב אוטומטי (`should_use_pgs_ocr`) לצנרת PGS כשקיים `hdmv_pgs_subtitle` ופולבק מלא ללא רגרסיה לצנרת דגימת פריימי הווידאו הקיימת כשאין PGS או כשהמשתמש בוחר On-Screen/Burned-in OCR.
- **On-Screen Text & Tactical Comms ([test_comms_onscreen.py](../backend/tests/pipeline/test_comms_onscreen.py), 30 טסטים):** רמות רגישות 1–3, חפיפה מותרת או נחתכת בין כתובית מסך לדיבור, מיזוג גילויי Typewriter והתראה בפריימים רצופים, בחירת פריימים לפי שינוי סצנה, Two-Pass Screening ב־OCR ([test_job_320de88c99_regressions.py](../backend/tests/unit/test_job_320de88c99_regressions.py)), שרשרת פילטרים של אודיו סראונד לקשר רדיו ב־FFmpeg, סיווג `COMMS`, והגדרת `onscreen_position` + E2E על forced track ועל Fake Vision.
- **End-Credits Detection ([test_credits_detect.py](../backend/tests/unit/test_credits_detect.py), 7 טסטים):** הבחנה בין רול קרדיטים גולל לבין סצנות mid-credits ו־post-credits (סגנון Marvel) ושמירתן מפני דילוג.
- **ערוץ כתוביות מוטמע והשלמת דיבור חסר ([test_embedded_subtitles.py](../backend/tests/pipeline/test_embedded_subtitles.py), 6 טסטים; [test_missing_speech.py](../backend/tests/unit/test_missing_speech.py), 7 טסטים):** העדפת ערוץ נקי על פני SDH, ניקוי תגיות לחישה, והשלמת משפטים שנדבקו או דולגו מול תוצרי Whisper בלי ליצור כפילויות.
- **שפה זרה (`test_foreign_speech.py`, 11 טסטים):** זיהוי מקטעי שפה זרה, קריאת כתוביות צרובות בתחתית המסך ומיזוגן בציר הזמן בלי לחפוף את הדיאלוג הראשי.
- **סנכרון כתוביות קיימות ([test_sync.py](../backend/tests/pipeline/test_sync.py), 20 טסטים):** פענוח קידודים (`UTF-8`, `UTF-16`, `cp1255` מנוקד, `cp1256` ערבית, `cp1251` קירילית, `cp1252` צרפתית), פרסור SRT/VTT/ASS, חישוב הזחה גלובלית, יחס קצב פריימים (`23.976` ↔ `25`) וזיהוי חיתוכים/עצירות באמצעות תכנות דינמי (Viterbi), התאמת עוגנים מקומית ועם AI, זיהוי כתוביות צרובות (`sync_burned`) והשלמת דיבור חסר בזמן סנכרון.
- **E2E Pipeline, הרצת שלב חוזרת ומנגנון Upload/Streaming:**
  - [test_pipeline_e2e.py](../backend/tests/pipeline/test_pipeline_e2e.py) (2 טסטים): צנרת מלאה מקליפ FFmpeg כולל הפקת עותקי שפות מרובות מתמלול יחיד.
  - [test_stage_rerun.py](../backend/tests/unit/test_stage_rerun.py) (6 טסטים): הפעלה מחודשת על מקטע נבחר מציר גל הקול, שמירת קטעים שמחוץ למקטע, ותמיכה ב־Undo.
  - [test_media_upload.py](../backend/tests/api/test_media_upload.py) (4 טסטים) ו־[test_upload_reservation.py](../backend/tests/api/test_upload_reservation.py) (3 טסטים): בדיקת Chunked upload deduplication לפי SHA-256, פרסור Byte-Range (`206` / `416`), ומניעת מחיקת upload שעדיין שמור להצעת reuse.

---

## 4. נושא 3 — זיהוי דוברים, מגדר, נמען ותרגום AI מרובה־ספקים

נושא זה מוודא שהמערכת מתרגמת עקבית ומדויקת דקדוקית (בייחוד בעברית ובערבית), מפרידה דוברים ודואגת לשרידות ולחיסכון בעלויות מול ספקי ה־AI.

- **Acoustic Diarization & Voice Pitch Gender:**
  - [test_diarization.py](../backend/tests/pipeline/test_diarization.py) (15 טסטים): הפקת פיצ'רים `80-bin fbank`, אשכול וקטורים (Clustering) מהיר ומווקטר ללא תלות ברשת, ספיגת חלונות בודדים בקליפ ארוך, התאמת דמויות דטרמיניסטית (`match-speakers`), מיזוג דוברים, ופולבק לא־קטלני כשקובץ ה־ONNX חסר.
  - [test_job_5b4c9f644a_polish.py](../backend/tests/unit/test_job_5b4c9f644a_polish.py) (7 טסטים) ו־[test_job_320de88c99_regressions.py](../backend/tests/unit/test_job_320de88c99_regressions.py): מניעת קריסת אשכולות בסרטים ארוכים (2+ שעות) ופיצול מחדש של אשכול מוגזם, ובידוד ("Quarantine") של מזהי דוברים לא מהימנים מפני הרעלת הגלוסרי.
  - [test_voice_gender.py](../backend/tests/unit/test_voice_gender.py) (6 טסטים) ו־[test_speaker_detect.py](../backend/tests/api/test_speaker_detect.py) (4 טסטים): מדידת תדר בסיס F0 ללא שגיאות אוקטבה, שמירת עליונות ראיית טקסט על הערכת קול, וחישוב חותמות פריימים לזיהוי חזותי מווידאו (`detect-speakers`).
- **Speaker Split & Listener / Addressee Resolution (מגדר הנמען):**
  - [test_speaker_split.py](../backend/tests/unit/test_speaker_split.py) (12 טסטים): פיצול שורה דו-דוברית (`- ... - ...`) באנגלית ובעברית תוך מניעת נגיעה בכותרות ממורכזות ובסוגריים.
  - [test_addressee.py](../backend/tests/pipeline/test_addressee.py) (20 טסטים): חוקי ההתפשטות של הנמען ("מי מדבר למי") בתוך שיחה דו-צדדית, שבירת רצף בעת כניסת דובר שלישי, שמירה על סצנות עימות, גילוי סתירה בלשון הפנייה בעברית ותיקון אוטומטי חוזר (2nd-pass check), שימוש ב־Ollama מקומי כ"דעה שנייה" בלבד (Pretag), ושמירת תג ידני.
  - [test_gender_video.py](../backend/tests/pipeline/test_gender_video.py) (5 טסטים): **בדיקה על קובץ וידאו אמיתי** ([conversation_2_genders.mp4](../backend/tests/fixtures/media/conversation_2_genders.mp4)) המאמתת איכותית את זיהוי הדובר והדוברת מהאודיו האמיתי והזנתם למתרגם.
- **ספקי AI מרובים, Google Flex ו־FinOps:**
  - [test_multi_provider_ai.py](../backend/tests/api/test_multi_provider_ai.py) (15 טסטים): ניהול Multi-Key Vault עם מיסוך סודות, סינון קפדני של יכולות מודלים לכל שלב (Translation / Glossary / Vision), דיסקברי חי מול OpenAI / Anthropic / Ollama `/api/show` (ללא דריסת הגדרות קיימות), פיצול batch אדפטיבי ואימות תמחור 2026.
  - [test_settings_pricing.py](../backend/tests/api/test_settings_pricing.py) (15 טסטים), [test_discovery_errors.py](../backend/tests/unit/test_discovery_errors.py) (5 טסטים), [test_llm_client_responses.py](../backend/tests/unit/test_llm_client_responses.py) (3 טסטים): תמחור, חישוב עלות לפרק/סרט, שגיאות רשת קריאות (שגיאת שקע `10013` / HTML 200 במקום JSON).
  - [test_flex.py](../backend/tests/pipeline/test_flex.py) (19 טסטים): תמחור `-50%`, timeout בן 2 דקות (`504 DEADLINE_EXCEEDED`), חזרה מיידית ל־Standard בעומס (`429`/`503`), כניסה ל־Cooldown אחרי כשלים עוקבים, ו־Single-shot Re-probe לחזרה ל־Flex.
  - [test_finops_optimizations.py](../backend/tests/pipeline/test_finops_optimizations.py) (10 טסטים) ו־[test_gemini_provider.py](../backend/tests/pipeline/test_gemini_provider.py) (6 טסטים): חיתוך גלוסרי דינמי ל־batch, סינון פריימים כפולים/ריקים ב־Pillow + dHash ב־Cost-Saver Mode, עצירה מיידית על מפתח שגוי וניסיון חוזר רק על אינדקסים חסרים או תרגומים קטועים.
- **עברית/RTL, זיכרון תרגום, גלוסרי סדרה, שפות נוספות ו־QA לשוני:**
  - [test_hebrew_workflow.py](../backend/tests/unit/test_hebrew_workflow.py) (5 טסטים) ו־[test_rtl_fixer.py](../backend/tests/unit/test_rtl_fixer.py) (6 טסטים): ליטוש עברית-לעברית (`ivrit-ai`), עיטוף BiDi עם `\u200f` ו־RLE, טקסט מעורב (עברית+אנגלית) והידמפוטנטיות.
  - [test_translation_memory.py](../backend/tests/api/test_translation_memory.py) (11 טסטים): שמירת **עריכות אנושיות בלבד** (Single edit, Replace All, Approve) והזרקה כהתייחסות ב־batches עוקבים.
  - [test_glossary_profiles.py](../backend/tests/api/test_glossary_profiles.py) (5 טסטים) ו־[test_language_copies.py](../backend/tests/api/test_language_copies.py) (6 טסטים): גלוסרי מצטבר לסדרה (`My Show (Arabic)`), והרצה סדרתית של שפות יעד נוספות בלי לחרוג ממגבלות Rate Limit.
  - [test_qa.py](../backend/tests/unit/test_qa.py) (5 טסטים): זיהוי אנגלית שנשארה (למעט ראשי תיבות מותרים), אי-התאמת מגדר ("את/אתה"), אי-התאמה לגלוסרי, תרגומים חסרים וחריגות זמן/חפיפות.

---

## 5. נושא 4 — סטודיו העריכה, ציר גל־קול, ביצועים וחוויית משתמש (Studio UI & API)

בדיקות אלו משלבות אימות Backend API (SQLite + Locking + Undo) עם בדיקות DOM/Store ב־**React Testing Library + Vitest**.

### 5.1 עריכת סגמנטים, מקביליות והיסטוריית Undo/Redo (Backend API)
- **CRUD, השחלה, מחיקה ומיזוג שכנים ([test_insert_segment.py](../backend/tests/api/test_insert_segment.py) — 9 טסטים, [test_merge_neighbours.py](../backend/tests/api/test_merge_neighbours.py) — 4 טסטים):** מספור מחדש אוטומטי, חסימת חפיפה (`409` כולל ציון שם השורה המתנגשת), התרת חפיפה של `ON_SCREEN` מול `DIALOGUE`, ומניעת מיזוג שורות שאינן צמודות באותו ערוץ.
- **Edit History (`test_edit_history.py`, 14 טסטים):** מודל בסגנון Photoshop — פתיחת הסטוריה רק בעריכה ראשונה, איחוד (Coalescing) הקלדות רצופות על אותה שורה לצעד אחד, Branching (עריכה אחרי Undo משמידה את הענף העתידי), קפיצה לכל שלב, שמירת מכסה מרבית, אימות `409` על Undo בזמן ריצה, ושרידות גם כש־segment ID נלקח ע"י פרויקט אחר.
- **Re-time & Re-translate & Batch Queue:**
  - [test_retime.py](../backend/tests/api/test_retime.py) (10 טסטים): דחיפת שורות מוקדמות לעבר דיבור ב־VAD ללא הזזת `ON_SCREEN` וללא יצירת חפיפות (`allow_silent_shift`), וגרירת מיקום שורה (`move`).
  - [test_row_translate.py](../backend/tests/api/test_row_translate.py) (10 טסטים): תרגום ממוקד לפי רשימת `segment_ids`, הערת משתמש + שמירה ל־context notes, ותאימות Think-level.
  - [test_edits_during_translation.py](../backend/tests/pipeline/test_edits_during_translation.py) (8 טסטים): הגנת שורות שהמשתמש ערך תוך כדי ריצת תרגום מקבילה (כולל ב־retry) מפני דריסה ע"י השרת, ו־`run_cancellable`.
  - [test_batch_queue_and_autosave.py](../backend/tests/api/test_batch_queue_and_autosave.py) (4 טסטים), [test_review_fixes.py](../backend/tests/api/test_review_fixes.py) (21 טסטים), [test_review_round2.py](../backend/tests/api/test_review_round2.py) (6 טסטים): סריאליזציית תור פרקים, הגנת ערכים סופיים (`math.isfinite`), ו־concurrency locks על undo והעלאה כפולה.

### 5.2 בדיקות ממשק, ביצועים וחוויית משתמש (Frontend Vitest — 29 קבצים, 156 טסטים)
הממשק נבדק ברמת רכיב, Store וזרימות עבודה ב־`jsdom`:
- **ממשק בחירת מקור PGS OCR ופולבק אוטומטי ([pgs_ocr_ui.test.tsx](../frontend/src/__tests__/pgs_ocr_ui.test.tsx), 2 טסטים — חדש):** בדיקת בחירת ברירת מחדל אוטומטית ל־Embedded PGS כש־`has_pgs_subtitles=true`, בחירת ערוץ עם תגית `[Forced]`, סינון *Forced subtitles only*, מעבר ידני ל־Video Frame OCR Fallback, והצגת הודעת סטטוס אוטומטית ללא לחיצות נוספות כשאין ערוצי PGS (לצד [settings_widgets.test.tsx](../frontend/src/__tests__/settings_widgets.test.tsx) ו־[audit_followups.test.tsx](../frontend/src/__tests__/audit_followups.test.tsx)).
- **ביצועי טבלה ווירטואליזציה ([subtitle_virtual_scroll.test.tsx](../frontend/src/__tests__/subtitle_virtual_scroll.test.tsx), 6 טסטים):** מדידה ע"י `React.Profiler` שטיקים שוטפים של התקדמות (`progress_percent` / `speed_factor`) **לא גורמים ל־re-render של הטבלה**; אימות גובה מדוד (`104px`), נעילת scroll anchoring, וקפיצה מיידית לשורה `#120` בטבלה של 200 שורות.
- **שיפורי UX חדשים בסטודיו ([studio_ux_enhancements.test.tsx](../frontend/src/__tests__/studio_ux_enhancements.test.tsx), 6 טסטים):**
  1. בקרי נגן: כפתור **`+3s`** (`player-forward3-btn`), מחזור מהירות ניגון (`1×`→`1.25×`→…), השתקת קול/סליידר עוצמה, ולופ כתובית פעילה בלחיצת `L` (`KeyL`).
  2. מדד CPL חי (Characters Per Line) במיקוד והדגשת שורות שחורגות מ־42 תווים או 2 שורות (`3L`).
  3. Popover אינטראקטיבי לשדה **Speaking to** עם עדכון מיידי (`PATCH ... addressee_gender`) וכפתור *Re-translate line* לשורה בודדת.
  4. פאנל מפוצל ניתן לשינוי גודל (`studio-split-handle`), כולל תמיכת חצים במקלדת, איפוס בלחיצה כפולה ושמירה ב־`localStorage`.
  5. סינון וחיפוש פרויקטים ב־Sidebar + כפתורי Bulk **Save next to video** ו־**Export ZIP**.
  6. שורת **Active Filter Chips** (`active-filters-bar`) עם איפוס בלחיצה אחת וקפיצה בין בעיות ב־`Alt+N` / `Alt+P`.
- **ציר גל הקול הכפול ([waveform_timeline.test.tsx](../frontend/src/__tests__/waveform_timeline.test.tsx), 3 טסטים; [stage_rerun.test.tsx](../frontend/src/__tests__/stage_rerun.test.tsx), 2 טסטים):** גרירה והגבלת התנגשות באותו ערוץ בלבד (במקביל לחפיפה מותרת עם ערוץ `ON_SCREEN`), שליחת `PATCH` יחיד בשחרור העכבר, תצוגת HUD חי בגרירת מיקום (delta וזמן יעד), ובחירת טווח `[ IN / OUT ]` / `Shift+Drag`.
- **אמינות Autosave, מעבר פרויקטים, חיפוש והודעות ([reliability_and_editor_roundtrip.test.tsx](../frontend/src/__tests__/reliability_and_editor_roundtrip.test.tsx) — 9 טסטים; [ux_improvements.test.tsx](../frontend/src/__tests__/ux_improvements.test.tsx) — 10 טסטים; [review_fixes.test.tsx](../frontend/src/__tests__/review_fixes.test.tsx) — 7 טסטים):** בדיקות flush בתוך חלון 600ms לפני ייצוא / Replace All / החלפת פרויקט, בדיקת SHA-256 בדפדפן, מיון טבעי `S01E01..S01E10` בתור עונה ([batch_queue_ingest.test.tsx](../frontend/src/__tests__/batch_queue_ingest.test.tsx)), צלצול והתראות רק כשהחלון ברקע ([job_finished_notifications.test.tsx](../frontend/src/__tests__/job_finished_notifications.test.tsx)), דיווח תקלה עם תצוגה מקדימה ([report_problem.test.tsx](../frontend/src/__tests__/report_problem.test.tsx)), והגדרות Multi-Provider ([multi_provider_settings.test.tsx](../frontend/src/__tests__/multi_provider_settings.test.tsx)), Key Onboarding ([first_run_modal.test.tsx](../frontend/src/__tests__/first_run_modal.test.tsx)) ו־Addressee UI ([addressee_ui.test.tsx](../frontend/src/__tests__/addressee_ui.test.tsx)).

---

## 6. נושא 5 — ייצוא, עיצוב, הטמעה בווידאו, אריזת פרויקטים ו־Creator Pack

- **פורמטי כתוביות, תמלולים ו־NLE:**
  - [test_srt_formatter.py](../backend/tests/unit/test_srt_formatter.py) (13 טסטים): עימוד חותמות זמן, פיצול שורות מאוזן, חישוב CPS, ייצוא SRT/VTT דו-לשוני, סימוני RTL (`\u200f`), ותגיות מיקום (`{\an4}..{\an9}` ב־SRT ו־`line`/`position` ב־VTT).
  - [test_ass_formatter.py](../backend/tests/unit/test_ass_formatter.py) (7 טסטים) ו־[subtitle_style.test.tsx](../frontend/src/__tests__/subtitle_style.test.tsx) (4 טסטים) ו־[creator_exports_and_karaoke.test.tsx](../frontend/src/__tests__/creator_exports_and_karaoke.test.tsx) (4 טסטים): עיצוב גודל/רקע/שקיפות, צביעה לפי דובר, הדגשת מילה-אחר-מילה / קריוקי (כולל צבע fallback `FACC15`), פריימי תצוגה מקדימה, וייצוא FCPXML (ערוצי עריכה), Markdown ו־DOCX ([test_nle_and_transcript_export.py](../backend/tests/unit/test_nle_and_transcript_export.py) — 4 טסטים).
- **Save Next to Video & Bulk Export:**
  - [test_save_next_to_video.py](../backend/tests/api/test_save_next_to_video.py) (7 טסטים): כתיבת `Movie.he.srt` בתיקיית המקור, הגנה מדריסה (`exists` עד שמאשרים `overwrite`), וסירוב ל־uploads.
  - [test_bulk_export.py](../backend/tests/api/test_bulk_export.py) (3 טסטים — חדש): ייצוא מרובה לקובץ ZIP עם מניעת התנגשות שמות (`dedupe`), שמירה מקבילית לצד הווידאו תוך דילוג בטוח על העלאות ו־UNC, ועדכון/ניקוי `addressee_gender` ברמת שורה.
- **הטמעה בווידאו (Soft MKV/MP4 + Burn-In) עם FFmpeg אמיתי ([test_embed_video.py](../backend/tests/pipeline/test_embed_video.py), 16 טסטים):** הפקת קבצי MKV/MP4 (`mov_text`) אמיתיים, fallback מ־NVENC ל־`libx264`, fallback של גופנים בין מערכות הפעלה, המרת צבעי Hex ל־BGR/Alpha של ASS, ביטול שמנקה קבצים חלקיים, ובדיקת תחומי עיצוב.
- **חבילות פרויקט `.subbuild` ([test_project_bundle.py](../backend/tests/api/test_project_bundle.py) — 7 טסטים; [project_bundle.test.tsx](../frontend/src/__tests__/project_bundle.test.tsx) — 4 טסטים):** ייצוא וייבוא עם היסטוריית undo וגלוסרי, בדיקות קבצים מזויפים וגודל מקסימלי, וקישור וידאו מחדש (`relink`).
- **Creator Pack ([test_creator_pack.py](../backend/tests/api/test_creator_pack.py) — 7 טסטים; [creator_pack.test.tsx](../frontend/src/__tests__/creator_pack.test.tsx) — 5 טסטים):** יצירת כותרות, תיאור יוטיוב עם Chapters מ־`0:00` (לפחות 3 פרקים בהפרש >= 10s), קליפים ל־Shorts של `10–60s` צמודי כתוביות, והעתקה/ייצוא Markdown.

---

## 7. נושא 6 — תשתית Desktop, עדכונים אוטומטיים, Watch Folders, GPU ומיגרציות

- **Auto-Updater וחתימות Release:**
  - [test_updater.py](../backend/tests/unit/test_updater.py) (33 טסטים), [test_release_signatures.py](../backend/tests/unit/test_release_signatures.py) (6 טסטים), [test_updater_zip_hardening.py](../backend/tests/unit/test_updater_zip_hardening.py) (9 טסטים), [update_available_dialog.test.tsx](../frontend/src/__tests__/update_available_dialog.test.tsx) (7 טסטים): השוואת תגיות Semver בלבד (התעלמות מ־dev commits), אימות חתימות SSH עם `git` + `ssh-keygen` אמיתיים, בדיקת commit של ארכיון ZIP מול התג החתום לפני פריסה, מחיקת קבצים שהוסרו בגרסה, ו־rollback מלא בכשל `pip`/`vite build`.
- **Desktop Launcher, Windows / macOS / Linux AppImage & GPU Runtime:**
  - [test_desktop_launcher.py](../backend/tests/unit/test_desktop_launcher.py) (17 טסטים), [test_linux_desktop.py](../backend/tests/unit/test_linux_desktop.py) (12 טסטים), [test_create_shortcut.py](../backend/tests/unit/test_create_shortcut.py) (3 טסטים), [test_gpu_runtime.py](../backend/tests/unit/test_gpu_runtime.py) (8 טסטים), [gpu_libs_dialog.test.tsx](../frontend/src/__tests__/gpu_libs_dialog.test.tsx) (3 טסטים): גשר `pywebview` (קבלת נתיב מקומי ב־Drag & Drop ללא העלאה, Native file/folder pickers, הגנת סגירה בזמן ריצה, Tray icon, הפניות קיצורי דרך, והתקנה מבודדת של ספריות NVIDIA בתוך ה־AppImage).
- **Watch Folders, Storage Cleanup, תשתית WS/Cancel ומיגרציית DB:**
  - [test_watch_folders.py](../backend/tests/api/test_watch_folders.py) (9 טסטים) + [watch_folders.test.tsx](../frontend/src/__tests__/watch_folders.test.tsx) (5 טסטים): המתנה להתייצבות גודל קובץ, התעלמות מתוצרי `.subs.mkv`/`.burned.mp4`, והפרדת מפתחות.
  - [test_storage_cleanup.py](../backend/tests/api/test_storage_cleanup.py) (7 טסטים): ניקוי קטגוריות בלבד תוך שמירת לוג פעיל, עבודות חיות ווידאו של המשתמש.
  - [test_ws_manager.py](../backend/tests/unit/test_ws_manager.py) (1 טסט), [test_cancel_thread_safety.py](../backend/tests/unit/test_cancel_thread_safety.py) (3 טסטים), [test_legacy_rename.py](../backend/tests/unit/test_legacy_rename.py) (6 טסטים): הגנה מפני לקוח WS תקוע, ביטול בטוח מתהליכונים שונים, ושדרוג DB היסטורי מ־SubForge Studio.

---

## 8. נושא 7 — חבילת Black-Box QA Automation חיצונית (`qa-automation-java`)

החבילה ([pom.xml](../qa-automation-java/pom.xml)) כתובה ב־**Java 21 + JUnit 5 + RestAssured 5.5 + Selenium WebDriver 4 (Page Object Model) + ExtentReports 5**.
- **איך היא רצה:** `SubBuildServerExtension` מרים שרת `uvicorn` אמיתי ונקי על פורט אקראי ועם `STORAGE_DIR` זמני, מייצר וידאו `.mkv` בן 4 שניות עם ערוץ כתוביות מוטמע דרך `ffmpeg`, ומספק תשתית **Hybrid API + UI Seeding** (`seedCompletedEmbeddedJob`) כך שבדיקות UI נכנסות ישר לעריכה בלי לחכות לתמלול Whisper.

### 8.1 Black-Box REST & Security Contracts (`tests/api/`)
| מחלקה | מתודות בדיקה ותיוג | מה נבדק בפועל |
|---|---|---|
| [SystemAndSecurityApiTest.java](../qa-automation-java/src/test/java/com/subbuild/qa/tests/api/SystemAndSecurityApiTest.java) | `systemInfoReturnsCatalogAndSecurityHeaders` (`smoke`), `updateCheckEndpointReturnsStructuredStatus`, `protectedEndpointsRequireSessionToken` (`PARAM`, `smoke`), `crossOriginStateChangesAreBlocked` (`security`), `networkPathsAreRejected` (`security`), `costEstimateCalculation` | חוזי אבטחה חיצוניים אמיתיים דרך HTTP: סירוב ללא `X-SubBuild-Token`, חסימת CSRF, סירוב UNC, כותרות CSP/XFO, קטלוג מודלים, בדיקת עדכונים, וחישוב עלות מול Cost-Saver. |
| [JobLifecycleApiTest.java](../qa-automation-java/src/test/java/com/subbuild/qa/tests/api/JobLifecycleApiTest.java) | `embeddedJobLifecycleAndExport` (`smoke`), `segmentCrudHistoryAndQaFlow` | מחזור חיים מלא: בדיקת `.mkv` עם ערוץ מוטמע, הרצה עד `COMPLETED`, ייצוא SRT/VTT, מחיקה, CRUD, Undo/Redo, ו־QA. |
| [RegressionApiTest.java](../qa-automation-java/src/test/java/com/subbuild/qa/tests/api/RegressionApiTest.java) | `splitMergeAndShiftSegmentsWithHistory`, `glossaryUpdateAndSeriesProfilePersistence`, `bilingualAndRtlExportContract`, `negativeSegmentValidationAndOverlaps`, `negativeJobAndSettingsErrors`, `negativeNonMediaPathsRejected` (`PARAM`, `security`), `jobLogExportAndSoftEmbed`, `multiProviderKeyVaultMasksSecretsAndManagesDefaults`, `mixedProviderSettingsAndCostEstimateAcrossProviders`, `catalogExposesEpisodeAndMovieBenchmarksAndStepCapabilities`, **`bulkExportZipAndBundleSecurityContract`** *(חדש)* | קצה־לקצה: פיצול/מיזוג/הזזת זמנים, פרופיל סדרה, חוזה דו-לשוני + UTF-8 BOM + `\u200f`, שגיאות `400`/`404`/`409`/`422`, דחיית סיומות לא-מדיה, הטמעה רכה ב־FFmpeg, ניהול Multi-Provider Keys, חוזה הערכת מחיר משולבת, ואימות **Bulk ZIP Export + נטרול `video_path` UNC בייבוא `.subbuild`**. |

### 8.2 Black-Box Browser E2E (`tests/ui/`, Selenium WebDriver 4 + Chrome/Chromium/Edge)
| מחלקה | מתודות בדיקה | מה נבדק בפועל בדפדפן |
|---|---|---|
| [IngestAndPresetsUiTest.java](../qa-automation-java/src/test/java/com/subbuild/qa/tests/ui/IngestAndPresetsUiTest.java) | `ingestProbeAndModeSwitchFlow` (`smoke`), `genrePresetsUpdateActiveBadge` (`PARAM`), `launchEmbeddedJobFromUi` | דילוג על Onboarding, מעבר מצבי Create/Sync, Probe לקובץ והצגת אומדן מחיר, בחירת 4 Genre Presets, ושיגור משימה מהממשק עד כניסה לסטודיו. |
| [StudioEditorUiTest.java](../qa-automation-java/src/test/java/com/subbuild/qa/tests/ui/StudioEditorUiTest.java) | `openSeededJobAndUpdateOnscreenPosition` (`smoke`), `insertReplaceUndoRedoQaAndSidebarCleanup` | פתיחת פרויקט מאוכלס-API, שינוי `onscreen_position` בשידור חי, הוספת שורה, Replace All, Undo/Redo, חלונית QA, וניקוי Sidebar Clear All. |
| [SettingsUiTest.java](../qa-automation-java/src/test/java/com/subbuild/qa/tests/ui/SettingsUiTest.java) | `languageThemeAndTogglesPersist` (`smoke`), `flexAndVisionResolutionPersist` | היפוך ממשק עברית/אנגלית (`dir="rtl"`/`"ltr"`), ערכת נושא Dark/Light, ושמירת מתגי Flex ורזולוציית Vision. |
| [RegressionUiTest.java](../qa-automation-java/src/test/java/com/subbuild/qa/tests/ui/RegressionUiTest.java) | `invalidMediaPathShowsErrorBanner`, `syncModeSubtitleUploadAndEncodingSelector`, `insertDialogBlocksOverlappingSegment`, `glossaryDialogSavesCharacterAndProfile`, `shiftTimePopoverPersistsTimingChange`, `helpScreenAndFaqAccordion`, `multiProviderKeysAddAndManageInSettingsUi`, `strictKeyAndStepFilteringInSettingsUi`, **`sidebarFilterActiveChipsAndPlayerControls`** *(חדש)* | באנר שגיאה לנתיב לא תקין, העלאת SRT לסנכרון + קידוד, חסימת הוספת כתובית חופפת, שמירת דמות ופרופיל, Shift Time, מסך Help & FAQ, ניהול מפתחות מרובי ספקים וסינון מודלים בהגדרות, וסינון פרויקטים ב־Sidebar, איפוס **Active Filter Chips** ובקרי נגן (`1.25×` / Loop). |

---

## 9. שערי איכות ב־CI/CD, פקודות הרצה ומגבלות סביבה ידועות

### 9.1 פקודות הרצה לפי שכבה
```powershell
# 1. Backend Pytest (מהתיקייה הראשית או backend/)
backend\.venv\Scripts\pytest.exe backend/tests -q                # כל 939 הבדיקות
backend\.venv\Scripts\pytest.exe backend/tests -m smoke -q       # 56 בדיקות Smoke מהירות
backend\.venv\Scripts\pytest.exe backend/tests -m security -q    # 85 בדיקות אבטחה

# 2. Frontend Checks + Vitest + Build
cd frontend
npm run lint     # oxlint (0 errors)
npm run build    # tsc -b && vitest run (156/156 across 29 specs) && vite build

# 3. Java Enterprise Black-Box QA (בסביבה עם Maven + Chrome/Chromium)
cd qa-automation-java
mvn clean test -Pregression   # רגרסיה מלאה + דוח ExtentReports HTML
mvn test -Psmoke              # חבילת Smoke מהירה
```

### 9.2 תזרים ה־CI ([Jenkinsfile](../Jenkinsfile) & GitHub Actions)
- **GitHub Actions (`.github/workflows/tests.yml`):** הרצת `pytest` + `pip-audit` ב־Backend, ו־`npm audit` + `oxlint` + `vitest` + `vite build` ב־Frontend.
- **Jenkins (Raspberry Pi 4 `aarch64`):** התקנת `.venv` ללא חבילות `nvidia-*`, בניית `frontend/dist` לפני Selenium כדי לבדוק את הבנדל האמיתי, והרצת Chrome/Chromium Headless אוטומטית עם פרסום JUnit XML ודוחות `ExtentReports` + צילומי מסך בכשל.

### 9.3 מגבלות סביבה וסטטוס עדכני
> [!NOTE]
> **סטטוס סביבת הפיתוח (Windows):**
> 1. **תיקון באגי בדיקות והיעדר `pytest` failures:** באג ה־CRLF ההיסטורי ב־`test_env_key_migration.py` תוקן (נכתב עם `write_bytes` כדי לשמר `\r\n` נקי), יחד עם תיקון התנאים המזויפים (`false-green`), דליפות ה־Store/WebSocket ולוקייטורים שנמצאו בביקורת האוטומציה.
> 2. **אין Maven (`mvn`) מקומית על המכונה הנוכחית:** מחלקות `qa-automation-java` החדשות והקיימות נבדקו סטטית מול חתימות ה־API, ה־Page Objects וה־DOM (`0` שגיאות קומפילציה צפויות), אך אינן מקומפלות/מורצות מקומית עד הרצה ב־Jenkins/סביבת Maven.
> 3. **מודל ONNX בקבצי Cache:** חלק מבדיקות הדיאריזציה על וידאו אמיתי ([test_gender_video.py](../backend/tests/pipeline/test_gender_video.py)) מדלגות (`skipped`) כאשר קובץ משקולות ה־ONNX אינו שמור מקומית ב־`backend/storage/models`.
