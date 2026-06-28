# SentryEye API

## Start the API

From the workspace root:

```bash
cd sentryeye-api
./scripts/run_api.sh
```

If your terminal is already inside `sentryeye-api`, do not run `cd sentryeye-api` again. Just run:

```bash
./scripts/run_api.sh
```

## Port Already In Use

If port `8000` is already occupied, the script prints the running process ID instead of starting a duplicate server.

Stop the running API with:

```bash
kill <PID>
```

Then start again:

```bash
./scripts/run_api.sh
```

Health check:

```bash
curl http://127.0.0.1:8000/api/v1/health
```

## Detection Mode

The deployed calibration uses an AI-sensitive threshold of `0.35`. This reduces AI images being mislabeled as real, but borderline real photos may be flagged as AI. Improving both sides requires fine-tuning with more real photos and modern AI failure cases.
