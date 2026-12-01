// ══════════════════════════════════════════════════════════════════════════════
// Jenkins Job DSL — Adaptive Pricing System
// Creates all jobs, views, and pipeline configurations
// Apply via: Manage Jenkins → Script Console, or Jenkins Job DSL Plugin
// ══════════════════════════════════════════════════════════════════════════════

// ── Main Pipeline Job ─────────────────────────────────────────────────────────
pipelineJob("adaptive-pricing/main-pipeline") {
    displayName("🤖 Adaptive Pricing — CI/CD Pipeline")
    description("""
        <h3>Adaptive E-Commerce Pricing System</h3>
        <p>Full CI/CD pipeline: Lint → Test → Build → Push → Deploy → Smoke Test</p>
        <ul>
            <li><b>Tech:</b> TFT, LSTM, XGBoost, FastAPI, Streamlit, PostgreSQL</li>
            <li><b>Infra:</b> Docker, Kubernetes (minikube), Jenkins</li>
        </ul>
    """)

    definition {
        cpsScm {
            scm {
                git {
                    remote {
                        url("https://github.com/your-org/adaptive-pricing.git")
                        credentials("github-credentials")
                    }
                    branches("*/main", "*/develop", "*/feature/*", "*/release/*")
                }
            }
            scriptPath("infrastructure/jenkins/Jenkinsfile")
            lightweight(true)
        }
    }

    triggers {
        githubPush()
        pollSCM("H/5 * * * *")
    }

    parameters {
        booleanParam("SKIP_TESTS",   false, "Skip unit/integration tests")
        booleanParam("RUN_TRAINING", false, "Trigger ML model retraining")
        booleanParam("DEPLOY_PROD",  false, "Deploy to production namespace")
        stringParam("TRAIN_EPOCHS",  "50",  "Training epochs")
    }

    properties {
        buildDiscarder {
            strategy {
                logRotator {
                    numToKeepStr("15")
                    artifactNumToKeepStr("5")
                }
            }
        }
        disableConcurrentBuilds()
    }
}


// ── ML Retraining Job ─────────────────────────────────────────────────────────
pipelineJob("adaptive-pricing/model-retraining") {
    displayName("🧠 Adaptive Pricing — Model Retraining")
    description("Weekly ML model retraining pipeline. Runs TFT + LSTM + XGBoost training.")

    triggers {
        cron("0 2 * * 0")   // Every Sunday at 2AM
    }

    definition {
        cps {
            script("""
                pipeline {
                    agent any
                    environment {
                        MODEL_DIR   = "models"
                        DATA_PATH   = "data/iPhone14_256GB_DailyDataset.csv"
                        TRAIN_EPOCHS = "50"
                    }
                    stages {
                        stage("Setup") {
                            steps {
                                sh "python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.backend.txt"
                            }
                        }
                        stage("Train Models") {
                            steps {
                                sh ". .venv/bin/activate && python -m backend.ml.train"
                            }
                        }
                        stage("Validate & Register") {
                            steps {
                                sh ". .venv/bin/activate && python3 scripts/validate_model.py"
                            }
                        }
                        stage("Archive Artifacts") {
                            steps {
                                archiveArtifacts artifacts: "models/**/*.keras, models/**/*.pkl, models/model_metrics.csv"
                            }
                        }
                    }
                    post {
                        success { echo "✅ Model retraining complete" }
                        failure { echo "❌ Model retraining failed" }
                    }
                }
            """)
            sandbox(true)
        }
    }
}


// ── PR Validation Job ──────────────────────────────────────────────────────────
pipelineJob("adaptive-pricing/pr-validation") {
    displayName("🔍 Adaptive Pricing — PR Validation")
    description("Fast feedback for pull requests: lint, test, build (no deploy).")

    definition {
        cpsScm {
            scm {
                git {
                    remote {
                        url("https://github.com/your-org/adaptive-pricing.git")
                        credentials("github-credentials")
                        refspec("+refs/pull/*:refs/remotes/origin/pr/*")
                    }
                    branches("\${ghprbActualCommit}")
                }
            }
            scriptPath("infrastructure/jenkins/Jenkinsfile")
            lightweight(true)
        }
    }

    parameters {
        booleanParam("SKIP_TESTS",   false, "Skip tests")
        booleanParam("RUN_TRAINING", false, "Skip training")
    }

    triggers {
        githubPullRequest {
            orgWhitelist("your-org")
            permitAll(false)
            triggerPhrase("retest this please")
        }
    }
}


// ── Dashboard View ────────────────────────────────────────────────────────────
listView("Adaptive Pricing") {
    description("All jobs for the Adaptive Pricing System")
    filterBuildQueue(false)
    filterExecutors(false)

    jobs {
        regex("adaptive-pricing/.*")
    }

    columns {
        status()
        weather()
        name()
        lastSuccess()
        lastFailure()
        lastDuration()
        buildButton()
    }
}
