# Viernes (Sprint 1)

Asistente personal local-first en Python con arquitectura modular y compuerta de aprobación **human-in-the-loop**.

## Alcance del Sprint 1

Incluido:
- Carga y validación de identidad (`config/identity.yaml`) y políticas (`config/policies.yaml`) con Pydantic v2 y PyYAML.
- Compuerta de aprobación (`src/gate/`) con códigos temporales de un solo uso almacenados únicamente como hash SHA-256.
- Verificación por `dtmf` o `voice` con respaldo automático a `dtmf` ante baja confianza STT sin quemar el reto.
- Registro de auditoría en JSONL (`logs/audit.jsonl`) sin códigos en texto plano ni hashes.
- CLI interactiva local y suite de pruebas con `pytest`.

Fuera de alcance por ahora:
- Telefonía real (Twilio / SIP).
- Control de escritorio (GUI / computer use).
- Integración con OpenJarvis.

## Estructura

```text
config/
  identity.yaml          # Nombre, alias y locale (fuente única de identidad)
  policies.yaml          # Políticas de TTL, intentos, canales y confianza STT
src/
  config_loader.py       # Carga y validación YAML con Pydantic v2
  gate/
    models.py            # Estados, canales, solicitud, reto y decisión
    verifier.py          # ApprovalVerifier (SHA-256, TTL, intentos, fallback)
  telemetry/
    audit_log.py         # Auditoría JSONL append-only
  main.py                # CLI interactiva local
tests/
  test_verifier.py       # Pruebas pytest de la compuerta de aprobación
pyproject.toml           # Configuración mínima de pytest (pythonpath = ["."])
```

## Requisitos e instalación

Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pydantic PyYAML pytest
```

## Cómo ejecutar la CLI local

Desde la raíz del proyecto:

```powershell
python -m src.main
```

La CLI lee el nombre e identidad directamente desde `config/identity.yaml`, crea una solicitud de prueba, muestra el código temporal simulado y permite probar intentos por `dtmf` o `voice` (simulando el nivel de confianza STT). Cada intento queda registrado en `logs/audit.jsonl`.

## Cómo ejecutar las pruebas

```powershell
pytest
```

(O explícitamente con el entorno virtual: `.\.venv\Scripts\python.exe -m pytest -v`.)
