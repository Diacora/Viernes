# Viernes (Sprints 1, 2 y 3)

Asistente personal local-first en Python con arquitectura modular, cerebro conversacional Gemini (`google-genai`), motor aislado mediante adaptadores y compuerta de aprobación **human-in-the-loop**.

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

Fuera de alcance por ahora:
- Telefonía real (Twilio / SIP).
- Control GUI completo de escritorio.

## Estructura

```text
.env.example             # Plantilla de GEMINI_API_KEY, GEMINI_MODEL y GEMINI_DEEP_MODEL
config/
  identity.yaml          # Nombre, alias y locale (fuente única de identidad)
  policies.yaml          # Políticas de TTL, intentos, canales y confianza STT
  openjarvis.yaml        # Referencia fijada (pin), sandbox y high_impact_tools
docs/
  openjarvis_pin.md      # Política de fijación y aislamiento de OpenJarvis
src/
  config_loader.py       # Carga y validación YAML con Pydantic v2
  adapters/
    openjarvis_runner.py # ViernesRunner, motor sandbox y hook OpenJarvis aislado
    local_engine.py      # LocalDesktopEngine (navegador, captura mss, shell_exec)
  brain/
    gemini_agent.py      # ViernesAgent (google-genai Interactions API + /deep)
  gate/
    models.py            # Estados, canales, solicitud, reto y decisión
    verifier.py          # ApprovalVerifier (SHA-256, TTL, intentos, fallback)
  telemetry/
    audit_log.py         # Auditoría JSONL append-only
  main.py                # CLI interactiva de la compuerta (Sprint 1)
  runner_demo.py         # Demo end-to-end del runner + auditoría (Sprint 2)
  chat_cli.py            # CLI conversacional con Gemini + herramientas reales (Sprint 3)
tests/
  test_verifier.py       # Pruebas pytest de la compuerta de aprobación
  test_runner_gate.py    # Pruebas pytest del runner y bloqueo de alto impacto
  test_local_engine.py   # Pruebas offline de LocalDesktopEngine
  test_gemini_agent.py   # Pruebas offline de ViernesAgent, /deep y seguridad OTP
pyproject.toml           # Configuración mínima de pytest (pythonpath = ["."])
```

## Requisitos e instalación

Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pydantic PyYAML pytest google-genai python-dotenv mss
Copy-Item .env.example .env
# Edita .env y coloca tu GEMINI_API_KEY real (.env está ignorado en .gitignore)
```

## Cómo ejecutar las CLIs

Desde la raíz del proyecto:

```powershell
# CLI conversacional con Gemini + herramientas reales (Sprint 3)
python -m src.chat_cli

# Demo end-to-end del runner (Sprint 2: acción segura + crítica + verificación JSONL)
python -m src.runner_demo

# CLI de compuerta de aprobación (Sprint 1)
python -m src.main
```

En `src.chat_cli` puedes usar `/deep <mensaje>` para activar `GEMINI_DEEP_MODEL` (`gemini-4-neon`) únicamente en ese turno aislado sin arrastrar el historial normal, `/reset` para reiniciar el contexto y `/exit` para salir. Todas las CLIs leen la identidad exclusivamente desde `config/identity.yaml` y registran cada evento en `logs/audit.jsonl`. Consulta [docs/openjarvis_pin.md](docs/openjarvis_pin.md) para el procedimiento de fijación de `open-jarvis/OpenJarvis`.

## Cómo ejecutar las pruebas

```powershell
pytest
```

(O explícitamente con el entorno virtual: `.\.venv\Scripts\python.exe -m pytest -v`.)
