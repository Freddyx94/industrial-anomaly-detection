# Postman collection

Requests and tests for the API in `api/`. Every request has tests: status code, response
format, score between 0 and 1, and the right error for bad input (wrong file type, photo too
small, unknown category, missing file).

| File | What it is |
|---|---|
| `inspection.postman_collection.json` | the requests and their tests (9 requests, 35 checks) |
| `local.postman_environment.json` | the API on your machine with the real models, category `bottle` |
| `ci.postman_environment.json` | the API with a stand-in model (random weights), category `widget`, as in CI |
| `examples/` | generated upload files, made by `scripts/make_postman_examples.py` |

The example photo is a drawn washer, not an MVTec photo. MVTec AD's photos may only be shared
for non-commercial use and under the same licence (CC BY-NC-SA 4.0), so the collection uses
none and can be passed on freely. Its score means nothing; the tests check how the API
answers, not what it decides.

## From the terminal (Newman)

Starts the API, runs all requests, stops the API. Needs Node.js.

```
scripts/run_postman_tests.sh        # real models (after scripts/export_serving_models.py)
scripts/run_postman_tests.sh ci     # stand-in model: no dataset, no download
scripts/check_docker.sh             # the same collection against the Docker container (real models)
scripts/check_docker.sh ci          # ... with the stand-in model (what CI runs)
```

## In the Postman app

1. Start the API: `.venv/bin/uvicorn api.main:app --port 8000`.
2. Import the collection and `local.postman_environment.json` (File > Import), then choose the
   environment "Local API, real models" at the top right.
3. Uploads use paths like `postman/examples/generated_part.png`. Postman reads them relative to
   its working directory: set Settings > General > Working directory to this project's folder.
4. Send one request, or run them all with the Collection Runner. The test results are in the
   "Test Results" tab of each response.

To try your own photo: in "Inspect a PNG photo", Body tab, choose another file for `file`.
