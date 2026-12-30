# Deployment Runbook: GitHub Repository and Render Service

This runbook is the user-facing instruction face for the two operations
only YOU can perform: publishing the project to GitHub and deploying the
prediction service to Render. Everything marked USER ACTION REQUIRED
needs your own accounts and credentials; the project agents cannot and
must not perform those steps for you. No URLs and no credentials are
invented anywhere in this file - every placeholder below is in angle
brackets and must be replaced with your real value.

## Current repository state (read this first)

The local repository at the project root is the development workspace. Its
single existing commit is NOT suitable for publishing as-is:

- it predates the final deliverables - README.md, predict.py, Dockerfile,
  requirements.txt, models/ and the executed notebook are not in it;
- its history carries large binary blobs (a ~20 MB dataset archive, a
  ~3 MB csv and a bytecode file) that would bloat a public repository;
- the working tree also holds the development scaffold and kernel
  governance surfaces, which are not part of the capstone and must not be
  published.

The chosen strategy is therefore to REUSE your existing repository
(datatalksclub_capstone01) but RESET its history to a single clean commit
containing only the capstone deliverables, then force-push. The clean file
list, a mandatory secret scan and the exact git commands are codified in
`scripts/capstone/prepare_submission.py`. Run it first:

```
.venv\Scripts\python.exe scripts/capstone/prepare_submission.py
```

It verifies every deliverable exists, scans the published set for secrets,
private keys and API keys (it must report `SECRET SCAN OK` before any git
step), and prints the step-by-step git sequence plus the recommended
capstone `.gitignore`.

Prerequisites:

- A GitHub account (you own datatalksclub_capstone01) and git installed
  locally.
- Docker Desktop installed and running (WSL2 backend on Windows; verify
  with `docker --version`). It is needed only for the local container
  check; Render builds the image in its own Docker environment.

## Part A - publish the clean capstone commit

1. USER ACTION REQUIRED: run the preparation tool and read its guide:
   `.venv\Scripts\python.exe scripts/capstone/prepare_submission.py`.
   Confirm `VERIFY OK` and `SECRET SCAN OK` before any git step. If the
   secret scan ever reports a hit, remove the material first - do not
   publish it.
2. USER ACTION REQUIRED: create a clean capstone `.gitignore` at the
   repository root from the content the tool prints, replacing the
   scaffold-era `.gitignore` for the submission.
3. USER ACTION REQUIRED: run the git sequence the tool prints. In short:
   reset to an orphan branch, unstage everything, stage exactly the
   deliverables the tool lists (never `git add -A`, which would also stage
   the scaffold), commit, replace the old main branch, and force-push:

   ```
   git checkout --orphan capstone-clean
   git rm -rf --cached .
   git add <the deliverables the tool lists> .gitignore
   git commit -m "Household Power Forecast capstone: EDA + LightGBM + FastAPI + Docker"
   git branch -D main
   git branch -m capstone-clean main
   git push -f origin main
   ```

   `origin` already points at datatalksclub_capstone01, so no `git remote
   add` is needed. If git asks for credentials, use your GitHub personal
   access token or the credential manager prompt; never paste a token into
   any file.
4. Record the pushed commit hash (`git rev-parse HEAD`); the course
   submission form asks for the repository URL and this commit id.

## Part B - local container check, then Render deployment

5. Local container check (verify the image before trusting a remote
   deploy): from the project root run `docker build -t
   household-power-forecast .` then `docker run --rm -p 8000:8000
   household-power-forecast` and repeat the health check against
   http://127.0.0.1:8000/health. The image excludes the raw dataset and
   the notebook by design.
6. USER ACTION REQUIRED: create a Render account (render.com) and, during
   onboarding, authorize GitHub so Render can list your repositories.
7. USER ACTION REQUIRED: in the Render dashboard choose New then Web
   Service, connect the datatalksclub_capstone01 repository and give the
   service a name (for example household-power-forecast).
8. USER ACTION REQUIRED: set the runtime environment to Docker (Render
   detects the Dockerfile at the repository root; pick Docker if asked),
   and select the Free instance type.
9. USER ACTION REQUIRED: deploy, then wait for the build to finish. The
   first build installs the pinned requirements and the libgomp1 runtime
   layer, so it can take several minutes; watch the build log for a green
   success line.
10. Open the service URL Render assigns to you (the format is
    https://<service-name>.onrender.com). Do not record or quote any live
    URL before the build succeeds and step 11 passes; the README keeps its
    deployment URL slot marked PENDING USER DEPLOYMENT until then.

## Part C - verification and teardown

11. Health and prediction verification on Render: open
    https://<service-name>.onrender.com/health and expect a JSON body with
    status ok plus the model name; open
    https://<service-name>.onrender.com/docs in the browser and send one
    POST /predict sample with any valid 72-length payload (the README API
    section carries a ready-made example). A cold first request can be
    slow - see step 13.
12. Record the live URL back into the README: once step 11 passes, replace
    the PENDING USER DEPLOYMENT marker in the README Deployment section
    with your real service URL, commit and push the change.
13. Cold-start warning: the Render free instance sleeps after about 15
    minutes without traffic; the first request after an idle period can
    take about a minute (the platform wakes the instance). This is
    expected free-tier behavior, not a service failure - tell reviewers
    or your submission notes that the first hit may be slow.
14. Teardown and cost avoidance: keep the Render service available at
    least until grading is complete - the reviewers need the live URL,
    just like the GitHub repository. Do not delete it before then. Only
    after the submission is fully graded, delete the Render service
    (dashboard: select the service, open Settings, choose Delete the
    service) so it cannot consume resources or accrue charges; the GitHub
    repository can be deleted or archived at that point too.

## Notes on the history reset

- The force-push in step 3 rewrites the remote history. After it, a fresh
  clone of datatalksclub_capstone01 contains only the single clean commit;
  the superseded heavy-blob commits become unreachable on GitHub and are
  not part of the visible history or any clone.
- The DSH scaffold and kernel-governance files stay on disk in the
  workspace but are deliberately NOT part of the submission commit; they
  remain untracked in the repository.