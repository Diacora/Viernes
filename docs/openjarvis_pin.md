# Fijación y aislamiento de `open-jarvis/OpenJarvis`

## Referencia fijada actual

- **Repositorio**: `https://github.com/open-jarvis/OpenJarvis`
- **Archivo de configuración**: `config/openjarvis.yaml`
- **`pinned_ref` actual**: `PLACEHOLDER_PIN_REQUIRED_TAG_OR_COMMIT_SHA` *(placeholder explícito; aún no apunta a una versión instalada)*

> **Regla estricta**: nunca apuntar a `main`, `master`, `HEAD`, `latest` ni ramas flotantes (`refs/heads/*`). `OpenJarvisConfig` valida y rechaza cualquier referencia flotante al cargar la configuración, y `OpenJarvisAdapterHook` impide ejecutar el runtime real mientras permanezca el placeholder.

## Cómo fijar una versión o commit verificable

1. Consultar tags o commits verificados del repositorio oficial:
   ```powershell
   git ls-remote --tags https://github.com/open-jarvis/OpenJarvis
   ```
2. Elegir un tag inmutable (p. ej. `vX.Y.Z`) o un commit SHA completo de 40 caracteres.
3. Reemplazar `pinned_ref` en `config/openjarvis.yaml` con ese tag o SHA exacto y actualizar esta nota con la fecha y motivo de la fijación.
4. Instalar la dependencia fijada dentro de `.venv`:
   ```powershell
   pip install "git+https://github.com/open-jarvis/OpenJarvis.git@<TAG_O_COMMIT_SHA>"
   ```
5. Conectar el motor mediante `OpenJarvisAdapterHook(config=..., executor=...)` sin editar el código interno de OpenJarvis.

## Por qué se aísla OpenJarvis detrás de `src/adapters/`

1. **Frontera de seguridad externa**: las decisiones human-in-the-loop (`ApprovalVerifier`), el registro inmutable de auditoría (`AuditLogger`), la lista multi-dominio de herramientas críticas (`high_impact_tools`) y el directorio aislado (`sandbox_dir`) viven fuera de OpenJarvis, por lo que una actualización del motor no puede eludir ni debilitar la compuerta de aprobación.
2. **Aislamiento del secreto OTP**: `ExecutionResult` nunca incluye el código temporal de aprobación. El código solo sale por un callback fuera de banda (`challenge_notifier(request, plain_code)`), impidiendo que el contexto del agente/LLM vea o reutilice el código.
3. **Cero parches internos**: mantener la integración en `src/adapters/openjarvis_runner.py` permite auditar, probar con motor simulado y actualizar el `pinned_ref` de forma limpia y reproducible.
