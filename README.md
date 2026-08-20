# Revenue Recovery AI

> **An autonomous AI agent that predicts, decides, executes, verifies, and learns from failed payment recovery actions.**

Revenue Recovery AI is a closed-loop recovery decision system designed to help businesses recover revenue from failed payments.

Instead of treating payment recovery as a simple rule-based retry workflow, the system combines:

- Customer and payment context
- Machine-learning recovery probability prediction
- Revenue-aware policy optimization
- Safe action execution with idempotency
- Outcome verification
- Feedback-driven learning
- A Streamlit dashboard for operational visibility

---

## 🚀 The Core Idea

A failed payment creates a revenue recovery opportunity.

The agent follows:

```text
DETECT
   ↓
UNDERSTAND
   ↓
PREDICT
   ↓
DECIDE
   ↓
ACT
   ↓
VERIFY
   ↓
LEARN
   ↺
```

The important architectural distinction is:

> **The ML model predicts outcomes. The policy engine makes the decision.**

The highest predicted probability is not automatically the final action. The policy layer considers the predicted recovery value together with action eligibility and policy scoring before selecting an action.

---

# 📊 Evaluation Results

The current simulated evaluation contains **6,898 recovery events**.

| Metric | Result |
|---|---:|
| Recovery opportunities | **6,898** |
| Revenue at risk | **₹45.59M** |
| Recovered revenue | **₹28.71M** |
| Revenue capture | **62.97%** |
| Recovery rate | **61.13%** |
| Completed agent executions | **6,898** |
| Failed agent executions | **0** |
| Model ROC-AUC | **0.7185** |
| Model F1 | **0.6291** |

These figures come from the project's simulated datasets and evaluation pipeline. They are not claims of live production payment recovery.

---

# 🤖 Agent Lifecycle

## 1. DETECT

The agent receives a recovery event associated with a failed payment.

It identifies:

- Recovery event
- Payment
- Customer
- Amount at risk
- Failure code
- Failure category

Example:

```text
Recovery event: REV_0000001
Payment: PAY_0000009
Amount at risk: ₹5,950
Failure: UPI_DECLINED
Category: payment_method
```

---

## 2. UNDERSTAND

The agent builds contextual understanding from customer and payment information.

Examples include:

- Customer profile
- Payment method
- Payment type
- Recurring status
- Attempt number
- Failure category
- Payment history features

This prevents the system from treating every failed payment identically.

---

## 3. PREDICT

The recovery probability model evaluates multiple possible recovery actions.

Current supported actions:

```text
retry_now
retry_later
create_payment_link
send_payment_link
send_reminder
```

For every action, the model estimates:

```text
P(recovery | customer, payment, action)
```

Example agent prediction:

```text
retry_now               36.69%
retry_later             47.49%
create_payment_link     66.38%
send_payment_link       66.98%
send_reminder           51.27%
```

The complete prediction vector is persisted in the execution trace so the dashboard can show the evidence behind the decision.

---

# 🧠 4. DECIDE

The policy engine converts model predictions into a revenue-aware action decision.

Conceptually:

```text
Predicted recovery probability
              +
Expected recovery value
              +
Action eligibility
              +
Policy scoring / constraints
              ↓
        Final decision
```

This separation is intentional.

The model answers:

> **"How likely is this action to recover the payment?"**

The policy engine answers:

> **"Which eligible action should the system actually take?"**

This makes the system easier to audit, tune, and extend.

---

# ⚡ 5. ACT

The selected action is passed to the action executor.

The executor provides:

- Action validation
- Idempotency
- Action IDs
- Execution status
- Metadata
- Audit logging
- Simulated execution mode

Example:

```text
Action: create_payment_link
Status: executed
Action ID: ACT_XXXXXXXXXXXX
```

The action layer is deliberately separated from the decision layer so real payment-provider integrations can be introduced later without changing the core policy architecture.

---

# 🔎 6. VERIFY

After execution, the outcome simulator produces an observed result.

Possible outcomes include:

```text
recovered
failed
pending
```

For a recovered payment, the system records the recovered amount.

Example:

```text
Outcome: recovered
Recovered amount: ₹25,000
```

This creates an explicit distinction between:

```text
Predicted recovery
        vs
Actual recovery
```

---

# 🔄 7. LEARN

Observed outcomes are written to the feedback layer.

The learning component analyzes:

- Recovery rate
- Recovered revenue
- Action performance
- Outcome distribution
- Action × outcome performance
- Best observed actions

The result can be used for future policy calibration and model improvement.

This closes the loop:

```text
Prediction
    ↓
Decision
    ↓
Execution
    ↓
Outcome
    ↓
Feedback
    ↓
Learning
    ↓
Future decisions
```

---

# 🏗️ System Architecture

```text
                    ┌──────────────────────┐
                    │   Recovery Event     │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │  Revenue Recovery    │
                    │       Agent          │
                    └──────────┬───────────┘
                               │
              ┌────────────────┴────────────────┐
              │                                 │
              ▼                                 ▼
    ┌──────────────────┐             ┌──────────────────┐
    │ Customer Context │             │ Payment Context  │
    └────────┬─────────┘             └────────┬─────────┘
             │                                │
             └────────────────┬───────────────┘
                              ▼
                    ┌──────────────────────┐
                    │ Recovery Probability │
                    │       Model          │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │    Policy Engine     │
                    │ Revenue-aware        │
                    │ decisioning          │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Action Executor    │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Outcome Verification │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Feedback + Learning  │
                    └──────────┬───────────┘
                               │
                               └──────► Policy / Model
                                        improvement
```

---

# 🧠 Machine Learning

The recovery probability model is trained from action-level historical observations.

The action history contains one observation for every:

```text
Recovery Event × Candidate Action
```

The current dataset contains:

```text
6,898 recovery events
×
5 candidate actions
=
34,490 action observations
```

The training pipeline uses:

- Numeric features
- Categorical features
- Group-based train/test splitting
- Recovery outcome as the target

## Group-based evaluation

The train/test split is performed by recovery event rather than randomly splitting individual action rows.

This is important because all five candidate actions for one recovery event are related.

The current evaluation:

```text
Train events: 5,518
Test events: 1,380

ROC-AUC: 0.7185
Accuracy: 0.6649
Precision: 0.6320
Recall: 0.6263
F1: 0.6291
```

The group leakage check passed during training.

---

# 📈 Policy Evaluation

The policy was evaluated against an oracle policy using the same simulated recovery environment.

Current results:

```text
AI expected recovery:     ₹26.52M
Oracle expected recovery: ₹29.78M

AI capture vs oracle:     89.06%
AI capture of risk:       58.17%
Oracle capture of risk:   65.31%

Average regret/event:     ₹514.05
```

This provides a more meaningful evaluation than model accuracy alone because the actual product objective is **revenue recovery**, not merely classification accuracy.

---

# 📊 Dashboard

The project includes a Streamlit dashboard for:

- Recovery performance
- Failure analysis
- Customer intelligence
- Priority analysis
- AI decisions
- Agent lifecycle
- Revenue impact

The **Agent Lifecycle** view provides event-level evidence for:

```text
Detect
Understand
Predict
Decide
Act
Verify
Learn
```

It also exposes the prediction vector and decision context when those fields are available in the execution trace.

---

# 📁 Project Structure

```text
revenue-recovery-agent/
│
├── backend/
│   ├── app/
│   │   ├── actions/
│   │   │   ├── action_executor.py
│   │   │   └── outcome_simulator.py
│   │   │
│   │   ├── agent/
│   │   │   ├── batch_runner.py
│   │   │   └── revenue_recovery_agent.py
│   │   │
│   │   ├── dashboard/
│   │   │   └── dashboard.py
│   │   │
│   │   ├── decision/
│   │   │   └── policy_engine.py
│   │   │
│   │   ├── evaluation/
│   │   │   ├── policy_evaluator.py
│   │   │   └── segment_evaluator.py
│   │   │
│   │   ├── learning/
│   │   │   └── feedback_learner.py
│   │   │
│   │   ├── ml/
│   │   │   └── recovery_predictor.py
│   │   │
│   │   └── simulator/
│   │       ├── action_history_generator.py
│   │       ├── data_generator.py
│   │       ├── outcome_model.py
│   │       ├── payment_generator.py
│   │       └── recovery_generator.py
│   │
│   └── ...
│
├── data/
│   ├── customers.csv
│   ├── payments.csv
│   ├── recovery_events.csv
│   ├── recovery_action_history.csv
│   └── evaluation outputs
│
├── models/
│   └── recovery_model_metrics.json
│
├── .gitignore
└── README.md
```

Runtime artifacts such as trained binary models, execution traces, audit logs, virtual environments, and secrets are intentionally excluded from the public repository.

---

# ⚙️ Installation

## 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/revenue-recovery-ai.git
cd revenue-recovery-ai
```

## 2. Create a virtual environment

### Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

## Train the recovery model

```powershell
python backend/app/ml/recovery_predictor.py
```

This creates the recovery probability model under:

```text
models/
```

The trained model is intentionally ignored by Git and can be regenerated locally.

---

## Test the policy engine

```powershell
python backend/app/decision/policy_engine.py
```

---

## Test action execution

```powershell
python backend/app/actions/action_executor.py
```

---

## Test outcome simulation

```powershell
python backend/app/actions/outcome_simulator.py
```

---

## Test feedback learning

```powershell
python backend/app/learning/feedback_learner.py
```

---

## Run the complete agent

```powershell
python backend/app/agent/revenue_recovery_agent.py
```

---

## Run batch evaluation

```powershell
python backend/app/agent/batch_runner.py
```

---

## Run the Streamlit dashboard

```powershell
python -m streamlit run backend/app/dashboard/dashboard.py
```

---

# 🔬 Evaluation Pipeline

The project includes separate evaluation stages:

```text
Action History
      ↓
ML Model Training
      ↓
Group-based Model Evaluation
      ↓
Policy Evaluation
      ↓
Agent Batch Execution
      ↓
Outcome Verification
      ↓
Feedback Learning
```

This allows model quality and business-policy quality to be evaluated separately.

---

# 🛡️ Reliability & Safety Design

The project includes several production-oriented concepts:

### Idempotent actions

Repeated execution of the same action can be detected using the action identity.

### Hidden-world separation

The agent does not receive the simulator's hidden recovery probabilities as part of its decision context.

### Group-based evaluation

Recovery events are kept together during train/test splitting to avoid action-level leakage.

### Action validation

The action executor validates supported recovery actions before execution.

### Auditability

Agent execution traces preserve the lifecycle and decision evidence.

### Simulation-first execution

The current implementation uses simulated execution and outcome verification. Real payment-provider APIs are intentionally not connected in this Buildathon version.

---

# 💡 Why This Is an Agent

This project is not just:

```text
Input → ML Model → Prediction
```

It is:

```text
Payment failure
      ↓
Context understanding
      ↓
Multi-action prediction
      ↓
Policy decision
      ↓
Action execution
      ↓
Observed outcome
      ↓
Feedback
      ↓
Learning signal
      ↓
Future policy/model improvement
```

The agent has:

- State
- Context
- Multiple possible actions
- Decision logic
- Tool/action execution
- Outcome observation
- Feedback
- Learning signals

That is the core reason the system is structured as an agent rather than a standalone classifier.

---

# 🏆 Buildathon Demo Flow

A concise demo can follow this sequence:

### 1. Show the business problem

```text
₹45.59M revenue at risk
```

### 2. Show the agent

```text
DETECT → UNDERSTAND → PREDICT → DECIDE → ACT → VERIFY → LEARN
```

### 3. Select a real recovery event

Show the customer/payment context.

### 4. Show prediction

Show all five candidate recovery actions and their probabilities.

### 5. Show policy decision

Explain:

> **The highest probability is not necessarily the final action. The policy engine converts model predictions into a revenue-aware decision.**

### 6. Show execution

Show the action ID and execution status.

### 7. Show verification

Show the actual recovery outcome.

### 8. Show learning

Show the feedback observation and learning signal.

### 9. Finish with business impact

```text
6,898 opportunities
₹45.59M at risk
₹28.71M recovered
62.97% revenue capture
```

---

# 🚧 Current Scope & Future Production Extensions

This Buildathon implementation uses synthetic data and simulated payment execution.

A production deployment could replace the simulation layer with:

- Payment gateway webhooks
- Real payment-provider APIs
- Production customer/payment databases
- Real notification providers
- Production observability
- Model monitoring
- Online policy calibration
- Experimentation / A-B testing
- Human approval workflows for high-risk actions

The agent/policy/action separation is designed so these integrations can be added without rebuilding the entire decision architecture.

---

# 👨‍💻 Project

**Revenue Recovery AI**

A closed-loop AI agent for intelligent payment recovery.

```text
Predict better.
Decide intelligently.
Act safely.
Verify outcomes.
Learn continuously.
```

---

## Disclaimer

This repository is a Buildathon/research prototype. The datasets and payment outcomes are simulated. No real customer payment information or live payment transactions are used by the included evaluation environment.
