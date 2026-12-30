# Deployment Runbook: GitHub Repository and Render Service

This runbook documents how this project is published to GitHub and deployed
to Render as a public web service. Publishing and deployment are complete;
the steps below are the reproducible path plus the operations that require
your own accounts. Everything marked USER ACTION REQUIRED needs your own
credentials. No URLs and no credentials are invented in this file - every
placeholder below is in angle brackets and must be replaced with your real
value.

## What is deployed

- Source: a GitHub repository holding the capstone deliverables (the
  committed tree only; the development scaffold is not part of the
  submission).
- Service: a Render web service that builds the repository Dockerfile and
  runs the FastAPI prediction service (predict.py) on the free instance
  type.
- Live URL: recorded in the README Deployment section once the service is
  healthy.

## Prerequisites

- A GitHub account and git installed locally.
- A Render account (render.com).
- Docker Desktop installed and running (WSL2 backend on Windows; verify
  with `docker --version`). It is needed only for the local container
  check; Render builds the image in its own Docker environment.

## Part A - publish the repository to GitHub

1. USER ACTION REQUIRED: create the GitHub repository (or reuse an
   existing one) and point the local `origin` remote at it. Stage exactly
   the capstone deliverables - never `git add -A`, which would also stage
   the development scaffold that is not part of the submission - then
   commit and push:

   ```
   git add <the deliverables> .gitignore
   git commit -m "Household Power Forecast capstone: EDA + LightGBM + FastAPI + Docker"
   git push -u origin main
   ```

2. Before publishing, scan the committed tree for accidental secrets (API
   keys, tokens, private keys). The README replication guide carries a
   ready-made grep command; review every hit and remove anything real.

3. Record the pushed commit hash (`git rev-parse HEAD`); the course
   submission form asks for the repository URL and this commit id.

## Part B - local container check, then Render deployment

4. Local container check (verify the image before trusting a remote
   deploy): from the project root run `docker build -t
   household-power-forecast .` then `docker run --rm -p 8000:8000
   household-power-forecast` and repeat the health check against
   http://127.0.0.1:8000/health. The image excludes the raw dataset and
   the notebook by design.

5. USER ACTION REQUIRED: create a Render account (render.com) and, during
   onboarding, authorize GitHub so Render can list your repositories.

6. USER ACTION REQUIRED: in the Render dashboard choose New then Web
   Service, connect your repository and give the service a name (for
   example household-power-forecast).

7. USER ACTION REQUIRED: set the runtime environment to Docker (Render
   detects the Dockerfile at the repository root; pick Docker if asked),
   and select the Free instance type.

8. USER ACTION REQUIRED: deploy, then wait for the build to finish. The
   first build installs the pinned requirements and the libgomp1 runtime
   layer, so it can take several minutes; watch the build log for a green
   success line.

## Part C - verification and teardown

9. Health and prediction verification on Render: open
   https://<RENDER_SERVICE>.onrender.com/health and expect a JSON body
   with status ok plus the model name; open
   https://<RENDER_SERVICE>.onrender.com/docs in the browser and send one
   POST /predict sample with any valid 72-length payload (the README API
   section carries a ready-made example). A cold first request can be
   slow - see step 11.

10. Record the live URL back into the README Deployment section once step
    9 passes, then commit and push the change.

11. Cold-start warning: the Render free instance sleeps after about 15
    minutes without traffic; the first request after an idle period can
    take about a minute (the platform wakes the instance). This is
    expected free-tier behavior, not a service failure - tell reviewers
    or your submission notes that the first hit may be slow.

12. Teardown and cost avoidance: keep the Render service available at
    least until grading is complete - the reviewers need the live URL,
    just like the GitHub repository. Do not delete it before then. Only
    after the submission is fully graded, delete the Render service
    (dashboard: select the service, open Settings, choose Delete the
    service) so it cannot consume resources or accrue charges; the GitHub
    repository can be deleted or archived at that point too.