# Viernes (Sprints 1 y 2)

Asistente personal local-first en Python con arquitectura modular, motor OpenJarvis aislado mediante adaptador y compuerta de aprobación **human-in-the-loop**.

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

Fuera de alcance por ahora:
- Telefonía real (Twilio / SIP).
- Control GUI completo de escritorio.

## Estructura

```text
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
  gate/
    models.py            # Estados, canales, solicitud, reto y decisión
    verifier.py          # ApprovalVerifier (SHA-256, TTL, intentos, fallback)
  telemetry/
    audit_log.py         # Auditoría JSONL append-only
  main.py                # CLI interactiva de la compuerta (Sprint 1)
  runner_demo.py         # Demo end-to-end del runner + auditoría (Sprint 2)
tests/
  test_verifier.py       # Pruebas pytest de la compuerta de aprobación
  test_runner_gate.py    # Pruebas pytest del runner y bloqueo de alto impacto
pyproject.toml           # Configuración mínima de pytest (pythonpath = ["."])
```

## Requisitos e instalación

Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pydantic PyYAML pytest
```

## Cómo ejecutar la CLI y el demo del runner

Desde la raíz del proyecto:

```powershell
# CLI de compuerta de aprobación (Sprint 1)
python -m src.main

# Demo end-to-end del runner (Sprint 2: acción segura + crítica + verificación JSONL)
python -m src.runner_demo
```

Ambas utilidades leen el nombre e identidad directamente desde `config/identity.yaml` y registran cada evento en `logs/audit.jsonl`. Consulta [docs/openjarvis_pin.md](docs/openjarvis_pin.md) para el procedimiento de fijación de `open-jarvis/OpenJarvis`.

## Cómo ejecutar las pruebas

```powershell
pytest
```

(O explícitamente con el entorno virtual: `.\.venv\Scripts\python.exe -m pytest -v`.)
