# Viernes (Sprints 1–6B)

Asistente personal local-first en Python con arquitectura modular, cerebro conversacional Gemini (`google-genai`), memoria persistente local en SQLite, integración opcional de Google Workspace (Gmail + Calendar), brief diario híbrido `/brief` bajo modelo **BYO (*Bring Your Own Credentials*)**, runtime desacoplado en memoria, interfaz flotante opcional en PySide6 con orbe orgánico audio-reactivo, voz bidireccional push-to-talk (STT + TTS) y compuerta de aprobación **human-in-the-loop**.

Política de privacidad para consentimiento OAuth: [PRIVACY.md](PRIVACY.md).

## Alcance actual

Incluido:
- **Sprint 1**:
  - Carga y validación de identidad (`config/identity.yaml`) y políticas (`config/policies.yaml`) con Pydantic v2 y PyYAML.
  - Compuerta de aprobación (`src/gate/`) con códigos temporales de un solo uso almacenados únicamente como hash SHA-256.
  - Verificación por `dtmf` o `voice` con respaldo automático a `dtmf` ante baja confianza STT sin quemar el reto.
  - Registro de auditoría en JSONL (`logs/audit.jsonl`) sin códigos en texto plano ni hashes.
  - CLI interactiva local (`src/main.py`) y suite `tests/test_verifier.py`.
- **Sprint 2**:
  - Configuración aislada de OpenJarvis (`config/openjarvis.yaml`) con `pinned_ref` explícito (prohíbe ramas flotantes como `main`), `sandbox_dir` (`.sandbox/`) y `high_impact_tools` multi-dominio.
  - Adaptador `ViernesRunner` (`src/adapters/openjarvis_runner.py`) que envuelve acciones de alto impacto detrás de `ApprovalVerifier` + `AuditLogger`, entrega el código OTP únicamente por callback fuera de banda (`challenge_notifier`) sin exponerlo en `ExecutionResult`, y ofrece `OpenJarvisAdapterHook` para conectar la versión fijada de OpenJarvis sin modificar su código interno.
  - Demo end-to-end no destructiva (`src/runner_demo.py`), documentación de pin ([docs/openjarvis_pin.md](docs/openjarvis_pin.md)) y pruebas (`tests/test_runner_gate.py`).
- **Sprint 3**:
  - Motor de acciones reales en PC (`src/adapters/local_engine.py`, `LocalDesktopEngine`): `browser_open_url` (solo `http://`/`https://`), `screen_capture_local` (captura PNG con `mss` confinada a `.sandbox/screenshots/`) y `shell_exec` (alto impacto con `timeout=15`, siempre bloqueada por `ViernesRunner`).
  - Cerebro Gemini (`src/brain/gemini_agent.py`, `ViernesAgent`) con el SDK oficial `google-genai` (Interactions API), *system prompt* generado exclusivamente desde `config/identity.yaml`, aislamiento total del OTP fuera del contexto de Gemini y enrutamiento manual `/deep` hacia `GEMINI_DEEP_MODEL` (`gemini-4-neon`) en turno aislado sin arrastrar el historial normal.
  - CLI conversacional (`src/chat_cli.py`) que muestra el nombre exacto de la herramienta y los argumentos/comando crudos completos antes de solicitar el OTP.
  - Pruebas offline determinísticas (`tests/test_local_engine.py`, `tests/test_gemini_agent.py`).
- **Sprint 4**:
  - Memoria persistente local en SQLite (`src/memory/store.py`, `MemoryStore` en `data/viernes_memory.db`, solo `sqlite3` estándar, `data/` ignorado en `.gitignore`) con recuerdos, recordatorios únicos o anuales (`recurrence="yearly"`), edición (`update_reminder`), borrado físico (`delete_reminder`), reprogramación transaccional atómica al marcar `done`, cálculo de "hoy" en zona horaria local convertido a UTC y guardia anti-secretos/OTP.
  - 7 herramientas de bajo impacto integradas en `LocalDesktopEngine` y `ViernesAgent` pasando por `ViernesRunner`: `memory_save`, `memory_search`, `reminder_create` (exige hora salvo `all_day=true`), `reminder_update`, `reminder_delete`, `reminder_list` y `reminder_done`.
  - Inyección delimitada en `<stored_context_data>...</stored_context_data>` con hora local + UTC, recuerdos relevantes y recordatorios vencidos/de hoy como datos no ejecutables.
  - Soporte opcional de navegador y perfil dedicado (`BROWSER_PATH`, `BROWSER_PROFILE`) en `browser_open_url` vía `subprocess.Popen(..., shell=False)`, aviso de recordatorios al iniciar `chat_cli.py` y comandos `/done <id>`, `/del <id>` y `/forget <id>`.
  - Pruebas offline determinísticas (`tests/test_memory_store.py`).
- **Sprint 5A**:
  - Adaptador aislado `GoogleWorkspaceEngine` (`src/adapters/google_workspace_engine.py`) y enrutador `CompositeEngine` (`src/adapters/composite_engine.py`) sin modificar `ViernesRunner` ni inflar `local_engine.py`.
  - 7 herramientas de Google Workspace: lectura directa (`gmail_search`, `gmail_read`, `calendar_list_events`), borrador seguro (`gmail_draft` vía `users.drafts.create` sin enviar), y acciones con efecto (`gmail_send`, `gmail_delete` vía `users.messages.trash` — nunca borrado permanente — y `calendar_write`), todas sujetas a `WORKSPACE_READ_ONLY` como defensa en profundidad.
  - Política de fricción en **3 niveles** para uso local diario:
    1. **Directo**: lecturas, `gmail_draft`, recordatorios locales en sesión limpia y `calendar_write` sin invitados en sesión limpia.
    2. **Confirmación rápida local `[s/N]`** (o modo voz con frase explícita y `stt_confidence >= 0.85` para `gmail_send`, sugiriendo `gmail_draft` si falla): `gmail_send`, `gmail_delete`, `calendar_write` con invitados o tras datos externos, y escrituras locales (`memory_save`, `browser_open_url`, recordatorios) cuando la sesión quedó *tainted*.
    3. **OTP fuerte fuera de banda** (`ViernesRunner` + `ApprovalVerifier`): reservado en `config/openjarvis.yaml` únicamente para `shell_exec`.
  - Defensa anti-prompt-injection: datos externos envueltos en `<external_untrusted_data nonce="...">...</external_untrusted_data>` con escape insensible a mayúsculas, y *taint tracking* persistente por sesión (hasta `/reset`).
  - Degradación limpia en `chat_cli.py` cuando `WORKSPACE_ENABLED=false` o falta el archivo OAuth, y banner crudo completo reutilizado en `[s/N]` y OTP.
  - Política de privacidad en [PRIVACY.md](PRIVACY.md) y pruebas offline en `tests/test_google_workspace.py`.
- **Sprint 5B**:
  - Comando `/brief` de solo lectura con rúbrica de prioridades híbrida BYO (`config/priorities.example.yaml` versionado; `config/priorities.yaml` ignorado en `.gitignore` con fallback automático al ejemplo).
  - Esquema Pydantic reutilizable `BriefReport` y motor `BriefEngine` en `src/core/brief.py` (listo para futura GUI en Sprint 6A): recordatorios vencidos y próximos de SQLite, agenda hoy/mañana/próximos dentro de la ventana móvil `lookahead_hours` (72 h por defecto) en zona horaria explícita (`zoneinfo` + `tzdata`), clasificación determinista (`urgent` > `actionable` / ruido promovido por evento próximo > `noise`), presupuesto estricto `budget.max_full_reads`, detección matemática de conflictos horarios (`conflicts`), compactado de eventos repetidos en terminal y síntesis acotada con `gemini-4-hydrogen` (nunca `gemini-4-neon`).
  - Al ejecutar `/brief`, la sesión queda marcada como `tainted` hasta `/reset` sin ejecutar escrituras ni envíos automáticamente; pruebas offline en `tests/test_brief.py`.
- **Sprint 6A**:
  - Controlador desacoplado en memoria `AssistantRuntime` (`src/core/runtime.py`, hilo trabajador serial sin servidor HTTP) con estados `RuntimeState`, metadatos seguros `ApprovalPrompt` (nunca OTP en texto plano), eventos thread-safe `RuntimeEvent` y puentes fail-closed (`threading.Event`) para Nivel 2 y Nivel 3 (`shell_exec`).
  - Interfaz flotante opcional en PySide6 (`src/ui/desktop_app.py`, `src/ui/brief_view.py`, `src/ui/hotkey.py`): burbuja flotante arrastrable pintada con `QPainter`, tarjeta expandible con renderizado estrictamente en texto plano anti-spoofing (Chat, `BriefReport` estructurado, badge `tainted`, `/deep` de un turno, paneles Nivel 2 y Nivel 3 con `EchoMode.Password` autolimpiable), bandeja del sistema (`QSystemTrayIcon`) y atajo global Windows `Ctrl+Alt+V` vía Win32 `RegisterHotKey` con degradación limpia.
  - Dependencia opcional `[project.optional-dependencies] gui = ["PySide6>=6.12.1"]` en `pyproject.toml` y pruebas offline en `tests/test_runtime.py` y `tests/test_desktop_ui.py`.
- **Sprint 6B**:
  - Pipeline de voz bidireccional desacoplado (`src/voice/`): push-to-talk STT en RAM vía Gemini multimodal (`GeminiAudioSTTProvider`), TTS neuronal con `edge-tts` + decodificación en memoria `miniaudio` y fallback automático offline a Windows `System.Speech` (`FallbackTTSProvider`), sanitizador `sanitize_for_speech` (limpia Markdown, URLs, IDs, timestamps ISO, trunca ~450 caracteres y bloquea/redacta OTPs, API keys, tokens y contraseñas), analizador espectral de 3 bandas (`AudioLevelFrame`) y controlador strict half-duplex con barge-in limpio (`VoiceSessionController`).
  - Extensión de `src/core/runtime.py` (cero imports de Qt) con estados `listening`/`speaking`, eventos `audio_level` (clamped `[0.0, 1.0]`), `transcript` y `voice_error`, garantizando que la voz nunca auto-aprueba Nivel 2 ni Nivel 3.
  - Rediseño orgánico/audio-reactivo del orbe (`src/ui/orb_widget.py`) con `QPainter` + mezcla aditiva (`CompositionMode_Plus`), 5 cintas de plasma con deformación polar armónica, micro-partículas orbitales, transiciones suaves de color en los 7 estados y pausa automática en `hideEvent`; controles `Hablar` / `Silenciar voz` en la tarjeta y atajo global secundario `Ctrl+Alt+Space`.
  - Dependencia opcional `[project.optional-dependencies] voice = ["edge-tts>=7.4.2", "miniaudio>=1.73"]` y pruebas offline en `tests/test_voice.py`, `tests/test_runtime.py` y `tests/test_desktop_ui.py`.

Fuera de alcance por ahora:
- Telefonía real (Twilio / SIP).
- Control GUI completo de escritorio.

## Estructura

```text
.env.example             # Plantilla de variables (.env, Gemini, navegador y Workspace)
PRIVACY.md               # Política de privacidad (BYO / pantalla OAuth Google Cloud)
config/
  identity.yaml            # Nombre, alias y locale (fuente única de identidad)
  policies.yaml            # Políticas de TTL, intentos, canales y confianza STT
  openjarvis.yaml          # Referencia fijada (pin), sandbox y high_impact_tools
  priorities.example.yaml  # Plantilla genérica BYO de prioridades para /brief
docs/
  openjarvis_pin.md        # Política de fijación y aislamiento de OpenJarvis
src/
  config_loader.py         # Carga y validación YAML con Pydantic v2
  core/
    brief.py               # BriefReport, BriefEngine híbrido y formateador /brief
    runtime.py             # AssistantRuntime desacoplado en memoria (hilo serial, puentes fail-closed)
  ui/
    desktop_app.py         # Orbe flotante PySide6, tarjeta expandible, voz y bandeja del sistema
    orb_widget.py          # Orbe orgánico audio-reactivo (QPainter + CompositionMode_Plus)
    brief_view.py          # Render estructurado de BriefReport en texto plano estricto
    hotkey.py              # Atajos globales Win32 RegisterHotKey (Ctrl+Alt+V y Ctrl+Alt+Space)
  voice/
    interfaces.py          # AudioLevelFrame, AudioBuffer en RAM, analizador 3 bandas y protocolos
    sanitizer.py           # Limpieza para TTS + bloqueo/redacción de OTPs y secretos
    stt.py                 # GeminiAudioSTTProvider (audio WAV estrictamente en RAM)
    tts.py                 # EdgeTTSProvider + WindowsSystemSpeechTTSProvider + FallbackTTSProvider
    audio_io.py            # VoiceSessionController (half-duplex + barge-in) y backends QtMultimedia
  adapters/
    openjarvis_runner.py     # ViernesRunner, motor sandbox y hook OpenJarvis aislado
    local_engine.py          # LocalDesktopEngine (navegador, captura mss, shell_exec, memoria)
    google_workspace_engine.py # GoogleWorkspaceEngine (OAuth Desktop, Gmail + Calendar)
    composite_engine.py      # CompositeEngine (enrutador local + Workspace)
  brain/
    gemini_agent.py      # ViernesAgent (google-genai Interactions API, /deep, taint tracking)
  gate/
    models.py            # Estados, canales, solicitud, reto y decisión
    verifier.py          # ApprovalVerifier (SHA-256, TTL, intentos, fallback)
  memory/
    store.py             # MemoryStore SQLite local (recuerdos y recordatorios)
  telemetry/
    audit_log.py         # Auditoría JSONL append-only
  main.py                # CLI interactiva de la compuerta (Sprint 1)
  runner_demo.py         # Demo end-to-end del runner + auditoría (Sprint 2)
  chat_cli.py            # CLI conversacional con Gemini + memoria + PC + Workspace
tests/
  test_verifier.py          # Pruebas pytest de la compuerta de aprobación
  test_runner_gate.py       # Pruebas pytest del runner y bloqueo de alto impacto
  test_local_engine.py      # Pruebas offline de LocalDesktopEngine
  test_gemini_agent.py      # Pruebas offline de ViernesAgent, /deep y seguridad OTP
  test_memory_store.py      # Pruebas offline de SQLite, zona horaria, perfil y memoria
  test_google_workspace.py  # Pruebas offline de Gmail, Calendar, OAuth, Composite y taint
  test_brief.py             # Pruebas offline de /brief, rúbrica híbrida, conflictos y budget
  test_runtime.py           # Pruebas offline del runtime serial, estados de voz, Nivel 2/3 y fail-closed
  test_desktop_ui.py        # Pruebas offline PySide6 (offscreen), orbe reactivo, voz, OTP y hotkeys
  test_voice.py             # Pruebas offline de sanitizador, half-duplex, barge-in, fallback TTS y cero WAV
pyproject.toml           # Dependencias base, extras opcionales [gui]/[voice] y configuración de pytest
```

## Requisitos e instalación

Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pydantic PyYAML pytest google-genai python-dotenv mss google-api-python-client google-auth-oauthlib google-auth-httplib2 tzdata
Copy-Item .env.example .env
# Edita .env y coloca tu GEMINI_API_KEY real (.env está ignorado en .gitignore)

# Opcional (Sprint 6A/6B): interfaz flotante de escritorio (PySide6) + voz bidireccional
pip install -e ".[gui,voice]"
# (o directamente: pip install --only-binary=:all: PySide6 edge-tts miniaudio)
```

## Configuración opcional de Google Workspace (Sprint 5A — modelo BYO)

Cada usuario debe crear su **propio proyecto en Google Cloud** (nunca compartas ni subas credenciales OAuth al repositorio):

1. En Google Cloud Console, habilita **Gmail API** y **Google Calendar API**.
2. Configura la pantalla de consentimiento OAuth (puedes enlazar [PRIVACY.md](PRIVACY.md)) y agrégate como usuario de prueba (*Test user*) si permaneces en modo *Testing*.
3. Crea una credencial de tipo **Desktop app** y descarga el archivo JSON. Google Cloud normalmente lo descarga con un nombre similar a `client_secret_<id>.apps.googleusercontent.com.json`.
4. Guárdalo dentro de `secrets/` (con su nombre original `secrets/client_secret_...json` o renombrado a `secrets/credentials.json`) y configura tu `.env`:
   ```dotenv
   WORKSPACE_ENABLED=true
   WORKSPACE_READ_ONLY=true
   GOOGLE_CREDENTIALS_PATH=secrets/client_secret_tu_archivo.json
   GOOGLE_TOKEN_PATH=secrets/token.json
   ```
5. **Scopes mínimos**:
   - Solo lectura (`WORKSPACE_READ_ONLY=true`): `gmail.readonly`, `calendar.readonly`.
   - Lectura y escritura (`WORKSPACE_READ_ONLY=false`): `gmail.modify` (lectura y papelera `trash`, sin borrado permanente), `gmail.send`, `calendar.events`.
6. **Cambio de solo lectura a escritura**: al cambiar `WORKSPACE_READ_ONLY=false`, la siguiente invocación detectará que `token.json` no posee los scopes de escritura y abrirá automáticamente el flujo de re-consentimiento (`access_type="offline"`, `prompt="consent"`).
7. **Aviso de modo Testing**: las apps en estado *Testing* en Google Cloud expiran su `refresh_token` aproximadamente cada **7 días**. Si expira, elimina `secrets/token.json` o deja que el asistente solicite un nuevo consentimiento.
8. **Degradación limpia**: si `WORKSPACE_ENABLED=false` o el archivo en `GOOGLE_CREDENTIALS_PATH` no existe, `src.chat_cli` arranca normalmente usando solo herramientas locales.

## Seguridad y modelo BYO (repositorio público)

- **Archivos que JAMÁS deben subirse a Git** (protegidos en `.gitignore`): `.env`, `.env.*` (solo `.env.example` está versionado), `secrets/`, `client_secret*.json`, `credentials*.json`, `token*.json`, `config/priorities.yaml` (solo `config/priorities.example.yaml` está versionado), `data/`, `logs/` y `.sandbox/`.
- **Tokens fuera de SQLite y logs**: los tokens OAuth viven únicamente en `GOOGLE_TOKEN_PATH`; jamás se escriben en `data/viernes_memory.db` ni en `logs/audit.jsonl`.
- **Riesgo de `shell=True` en `shell_exec` y mitigación**: `LocalDesktopEngine.shell_exec` usa `subprocess.run(..., shell=True, timeout=15)` para soportar comandos y built-ins de terminal de Windows (como `dir` o `python --version`), lo cual conlleva riesgo inherente de inyección si se ejecutara sin control. Como mitigación:
  1. `shell_exec` está fijada como herramienta de alto impacto en `config/openjarvis.yaml` y solo puede ejecutarse pasando por `ViernesRunner` + `ApprovalVerifier`.
  2. El código OTP se entrega únicamente fuera de banda (`challenge_notifier`), se almacena solo como hash SHA-256 con TTL e intentos limitados y jamás entra al contexto de Gemini.
  3. Antes de solicitar el OTP, `chat_cli.py` imprime el **comando crudo completo sin abreviar ni parafrasear** para inspección humana obligatoria.
  4. Todo intento y decisión queda registrado en `logs/audit.jsonl`.

## Cómo ejecutar las CLIs y la interfaz flotante

Desde la raíz del proyecto:

```powershell
# Interfaz flotante de escritorio (Sprint 6A: burbuja + tarjeta + bandeja + Ctrl+Alt+V)
.\.venv\Scripts\python.exe -m src.ui.desktop_app
# Opcional: iniciar directo en bandeja sin mostrar la burbuja flotante
.\.venv\Scripts\python.exe -m src.ui.desktop_app --hidden

# CLI conversacional con Gemini + herramientas reales (Sprint 3–5B)
python -m src.chat_cli

# Demo end-to-end del runner (Sprint 2: acción segura + crítica + verificación JSONL)
python -m src.runner_demo

# CLI de compuerta de aprobación (Sprint 1)
python -m src.main
```

En la interfaz flotante (`src.ui.desktop_app`), haz clic en el orbe o pulsa `Ctrl+Alt+V` para abrir/cerrar la tarjeta; pulsa `Ctrl+Alt+Space` (o el botón `Hablar`) para dictado push-to-talk (o interrumpir/barge-in mientras habla) y usa `Silenciar voz` para mutear el TTS. Puedes controlar la visibilidad del orbe con `/bubble [on|off]` o iniciar oculto con `--hidden` (`--no-bubble`), y el menú de bandeja permite Mostrar/Ocultar, Mostrar/Ocultar burbuja, Ejecutar Brief, Reset sesión y Salir limpiamente. Para `shell_exec` (Nivel 3), el código OTP se imprime únicamente fuera de banda en la terminal/stderr y nunca se muestra dentro de la tarjeta, nunca se lee por TTS ni entra al historial del modelo.

### Privacidad de voz (Sprint 6B)
- **Micrófono cerrado por defecto**: no existe escucha continua (*wake word*); el micrófono se abre únicamente mientras el usuario activa push-to-talk (`Hablar` o `Ctrl+Alt+Space`) y se cierra al soltar/detener o mientras el asistente habla (*strict half-duplex*).
- **Sin grabaciones en disco**: todo el audio capturado (STT) y sintetizado (TTS) permanece estrictamente en RAM; jamás se escriben archivos `.wav` ni `.mp3` en disco.
- **Sin auto-aprobación por voz**: las transcripciones jamás aprueban Nivel 2 ni Nivel 3; ante una acción protegida, el asistente solo avisa verbalmente ("Necesito tu confirmación en pantalla") y exige confirmación o OTP en la tarjeta.

En `src.chat_cli` puedes usar `/brief` para generar tu resumen diario priorizado (solo lectura; marca la sesión como *tainted* hasta `/reset`), `/deep <mensaje>` para activar `GEMINI_DEEP_MODEL` (`gemini-4-neon`) únicamente en ese turno aislado sin arrastrar el historial normal, `/done <id>` para completar un recordatorio, `/del <id>` para eliminar un recordatorio permanentemente, `/forget <id>` para borrar un recuerdo, `/reset` para reiniciar el contexto (y limpiar el *taint tracking* de sesión) y `/exit` para salir. Para personalizar tu rúbrica de `/brief`, copia `config/priorities.example.yaml` a `config/priorities.yaml` (ignorado en `.gitignore`). Opcionalmente configura `BROWSER_PATH` y `BROWSER_PROFILE` en `.env` para abrir URLs en un navegador/perfil concreto (p. ej. Brave). Todas las CLIs leen la identidad exclusivamente desde `config/identity.yaml` y registran cada evento en `logs/audit.jsonl`. Consulta [docs/openjarvis_pin.md](docs/openjarvis_pin.md) para el procedimiento de fijación de `open-jarvis/OpenJarvis`.

## Cómo ejecutar las pruebas

```powershell
pytest
```

(O explícitamente con el entorno virtual: `.\.venv\Scripts\python.exe -m pytest -v`.)
