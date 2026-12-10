# Koharu translator

Translation engines receive ordered text segments. The translator tries the
requested engines in order and accepts the first response with one translation
per segment. A nonblank source requires a nonblank translation.

Machine translation engines receive text. Vision-capable engines can also
receive the page image and request instructions. The server configures provider
endpoints and model names at startup. See the [server configuration](../../README.md#configuration)
for credentials and per-request options.
