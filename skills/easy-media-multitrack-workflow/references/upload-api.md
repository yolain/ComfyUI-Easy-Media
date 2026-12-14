# Media Upload and Path Recording

This reference explains how to place assets from the Codex context in the target ComfyUI `input` directory. Prefer the ComfyUI address supplied by the user; when none is provided, first read `COMFYUI_URL` from the Easy Media package's `config.yaml`, falling back to `http://127.0.0.1:8188` only when the file or field is missing, including an empty value. Upload, queue, and history requests for one workflow execution must all use the same instance.

For address resolution and configuration-file discovery, see [Submission reference](execution-api.md#address-and-preflight). Replace the local address in the curl examples below with the resolved address.

## Upload to an input subdirectory

The frontend uses ComfyUI's `/upload/image` endpoint for images, audio, and video and passes the input subdirectory:

```bash
curl --fail-with-body --silent --show-error \
  -X POST http://127.0.0.1:8188/upload/image \
  -F 'image=@/absolute/path/to/clip.mp4' \
  -F 'type=input' \
  -F 'overwrite=false' \
  -F 'subfolder=codex/session-name'
```

The response is normally:

```json
{"name":"clip.mp4","subfolder":"codex/session-name","type":"input"}
```

The `file_path` written to TRACK_DATA must use the relative path assembled from the response, `subfolder/name`, and `source_type` must be `input`. Do not write the local absolute path used before upload or assume that the server did not rename a duplicate file.

## Upload to the general root directory

`POST /easy-media/upload` accepts any media file and writes it to the input root, but the current implementation does not support subdirectories:

```bash
curl --fail-with-body --silent --show-error \
  -X POST http://127.0.0.1:8188/easy-media/upload \
  -F 'file=@/absolute/path/to/audio.wav'
```

The response is `{"file_name":"..."}`. Use this endpoint only when `/upload/image` is unsuitable and the user does not need a subdirectory.

## URL assets

`POST /easy-media/download-url` downloads a URL to the input root:

```bash
curl --fail-with-body --silent --show-error \
  -X POST http://127.0.0.1:8188/easy-media/download-url \
  -H 'Content-Type: application/json' \
  --data '{"url":"https://example.com/media.mp4"}'
```

If the user wants to retain a remote reference rather than download it, use `source_type: "url"` and a `url` field in TRACK_DATA. Do not send private media to a remote service without the user's authorization.

## Post-upload checks

- Choose a stable relative subdirectory without `..`, such as `codex/<project-or-date>`.
- Check the HTTP status and JSON response for every file; stop on failure and do not write failed media into the timeline.
- Upload each asset only once and reuse the returned path.
- Use `GET /easy-media/media/recent?source=inputs&type=all&subfolder=...` to inspect recent files when needed.
- Uploading changes external state; a dry-run workflow patch does not roll back uploaded files.
