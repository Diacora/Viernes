# Política de Privacidad — Viernes Local

**Última actualización:** 20 de diciembre de 2026

Viernes Local es un asistente personal de código abierto que se ejecuta de forma local en el equipo de cada usuario bajo un modelo **BYO (*Bring Your Own Credentials*)**.

## Datos a los que accede
Cuando el usuario habilita de forma explícita la integración de Google Workspace y otorga consentimiento OAuth 2.0, la aplicación puede acceder a:
- **Gmail:** búsqueda y lectura de mensajes (y envío o movimiento a papelera únicamente en modo lectura/escritura tras aprobación manual).
- **Google Calendar:** lectura de eventos del calendario principal (y creación únicamente en modo lectura/escritura tras aprobación manual).

## Uso y almacenamiento
- **Sin servidores propios:** Viernes Local no opera servidores centrales ni transmite credenciales, tokens OAuth ni datos personales al desarrollador del proyecto ni a terceros para publicidad o analítica.
- **Almacenamiento local:** los tokens OAuth (`token.json`) y credenciales del usuario residen únicamente en su equipo local dentro de rutas ignoradas por Git (`secrets/`).
- **Procesamiento mediante IA:** los fragmentos de correo o calendario consultados por solicitud del usuario se envían únicamente al endpoint de API configurado por el propio usuario (por defecto, Google Gemini API con su propia clave).

## Revocación y contacto
El usuario puede revocar el acceso en cualquier momento desde la configuración de permisos de su cuenta de Google y eliminar los archivos locales en `secrets/`.

Contacto: **diacoragg@gmail.com**
