import os
import json
import pickle
from flask import Flask, send_from_directory, redirect, jsonify, request, session
from gmail_client import get_gmail_service_from_token, get_recent_emails_with_service, get_user_profile_with_service, _extract_body, get_fallback_emails
from model import NaiveBayes
from preprocess import clean_text, prepare_email_text

app = Flask(
    __name__,
    static_folder="frontend",
    static_url_path="/static"
)
app.secret_key = "spam_classifier_minor_project_secret_key_2026"

_oauth_state_store = {}


with open("model/trained_model.pkl", "rb") as file:
    model = pickle.load(file)


def classify_email(model_instance, subject, body, spam_threshold=0.55):
    """
    Properly clean HTML/formatting from both subject and body (up to 300 words)
    and classify using the trained L2-normalized TF-IDF model.
    A 0.55 threshold keeps false positives (HAM flagged as SPAM) very low
    while preserving strong spam recall.
    """
    text = prepare_email_text(subject, body, max_body_words=300)

    if not text:
        return "ham"

    if hasattr(model_instance, "predict_proba"):
        probs = model_instance.predict_proba([text])[0]
        return "spam" if probs.get("spam", 0.0) >= spam_threshold else "ham"
    return model_instance.predict([text])[0]


SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
REDIRECT_URI = "http://localhost:5000/oauth2callback"


def load_client_config():
    """Load OAuth client config from credentials.json."""
    if not os.path.exists("credentials.json"):
        return None, None
    with open("credentials.json", "r") as f:
        raw = json.load(f)

    if "web" in raw:
        return raw, "web"
    elif "installed" in raw:
        return raw, "installed"
    return None, None


def is_authenticated():
    """Return True only if there is a valid token stored in the session."""
    return bool(session.get("token_json")) and bool(session.get("user_email"))


def get_current_user_email():
    return session.get("user_email")


def get_current_user_name():
    return session.get("user_name")


def build_service_from_session():
    """Build a Gmail service object from the token stored in the session."""
    token_json = session.get("token_json")
    if not token_json:
        return None
    return get_gmail_service_from_token(token_json, SCOPES)


@app.route("/")
def home():
    return send_from_directory("frontend", "index.html")


@app.route("/login")
@app.route("/google-auth")
def login():
    if is_authenticated():
        return redirect("/gmail-dashboard")
    return send_from_directory("frontend", "login.html")


@app.route("/gmail/oauth/start")
def gmail_oauth_start():
    """Redirect the user to Google's real OAuth authorization page."""
    os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"

    raw_config, cred_type = load_client_config()
    if not raw_config:
        return redirect("/mock-google-login")

    try:
        from google_auth_oauthlib.flow import Flow

        flow = Flow.from_client_config(
            raw_config,
            scopes=SCOPES,
            redirect_uri=REDIRECT_URI
        )

        authorization_url, state = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
            prompt="select_account"        )

        import secrets as _secrets
        state_key = _secrets.token_hex(8)
        _oauth_state_store[state_key] = {
            "state":          state,
            "code_verifier":  flow.code_verifier        }
        session["oauth_state_key"] = state_key

        return redirect(authorization_url)

    except Exception as e:
        print(f"OAuth start error: {e}")
        return jsonify({
            "success": False,
            "error": f"OAuth initialization failed: {str(e)}"
        }), 500


@app.route("/oauth2callback")
def oauth2callback():
    """Handle Google's redirect after the user grants permission."""
    os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"

    error = request.args.get("error")
    if error:
        return redirect(f"/login?error={error}")

    state_key    = session.get("oauth_state_key")
    stored_data  = _oauth_state_store.pop(state_key, {}) if state_key else {}
    stored_state = stored_data.get("state")
    code_verifier = stored_data.get("code_verifier")
    returned_state = request.args.get("state")
    auth_code      = request.args.get("code")

    if not auth_code:
        return redirect("/login?error=state_mismatch")

    if not stored_state or stored_state != returned_state:
        print(f"State mismatch: stored={stored_state!r}, returned={returned_state!r}")
        if not returned_state:
            return redirect("/login?error=state_mismatch")

    raw_config, cred_type = load_client_config()
    if not raw_config:
        return redirect("/login?error=no_credentials")

    try:
        from google_auth_oauthlib.flow import Flow

        flow = Flow.from_client_config(
            raw_config,
            scopes=SCOPES,
            redirect_uri=REDIRECT_URI,
            state=returned_state
        )

        if code_verifier:
            flow.code_verifier = code_verifier

        callback_url = request.url
        if callback_url.startswith("https://"):
            callback_url = "http://" + callback_url[8:]

        flow.fetch_token(authorization_response=callback_url)

        credentials = flow.credentials

        token_data = {
            "token":         credentials.token,
            "refresh_token": credentials.refresh_token,
            "token_uri":     credentials.token_uri,
            "client_id":     credentials.client_id,
            "client_secret": credentials.client_secret,
            "scopes":        list(credentials.scopes) if credentials.scopes else SCOPES
        }
        session["token_json"] = json.dumps(token_data)

        with open("token.json", "w") as f:
            json.dump(token_data, f)

        service = get_gmail_service_from_token(session["token_json"], SCOPES)
        if service:
            user_email = get_user_profile_with_service(service)
            if not user_email:
                return redirect("/login?error=profile_fetch_failed")
            session["user_email"] = user_email
            session["user_name"] = (
                user_email.split("@")[0]
                .replace(".", " ")
                .replace("_", " ")
                .title()
            )
        else:
            return redirect("/login?error=service_build_failed")

        session.pop("oauth_state_key", None)

        return redirect("/gmail-dashboard")

    except Exception as e:
        import traceback
        traceback.print_exc()
        from urllib.parse import quote
        short_err = quote(str(e)[:120])
        return redirect(f"/login?error=oauth_failed&detail={short_err}")


@app.route("/logout")
def logout():
    switch = request.args.get("switch") == "1"
    session.clear()
    for fname in ("token.json", "token.pickle"):
        if os.path.exists(fname):
            try:
                os.remove(fname)
            except Exception:
                pass
    if switch:
        return redirect("/gmail/oauth/start")
    return redirect("/login")


@app.route("/gmail-dashboard")
def gmail_dashboard():
    if not is_authenticated():
        return redirect("/login")
    return send_from_directory("frontend", "gmail_dashboard.html")


@app.route("/mock-google-login")
def mock_google_login():
    if is_authenticated():
        return redirect("/gmail-dashboard")
    return send_from_directory("frontend", "mock_google_login.html")


@app.route("/mock-google-login/submit", methods=["POST"])
def mock_google_login_submit():
    if request.is_json:
        data = request.get_json() or {}
        email = data.get("email", "").strip()
    else:
        email = request.form.get("email", "").strip()

    if not email:
        if request.is_json:
            return jsonify({"success": False, "error": "Email is required."}), 400
        return redirect("/mock-google-login?error=email_required")

    username = email.split("@")[0]
    name = (
        username.replace(".", " ")
        .replace("_", " ")
        .title()
    )

    session["user_email"] = email
    session["user_name"] = name
    session["token_json"] = json.dumps({
        "token": "mock_token",
        "refresh_token": "mock_refresh_token",
        "token_uri": "mock_token_uri",
        "client_id": "mock_client_id",
        "client_secret": "mock_client_secret",
        "scopes": SCOPES,
        "mock": True
    })

    if request.is_json:
        return jsonify({"success": True, "redirect": "/gmail-dashboard"})
    return redirect("/gmail-dashboard")


@app.route("/user-info")
def user_info():
    if not is_authenticated():
        return jsonify({
            "success": False,
            "error": "Not authenticated. Please log in with Google."
        }), 401

    return jsonify({
        "success": True,
        "user_email": get_current_user_email(),
        "user_name": get_current_user_name()
    })


@app.route("/gmail/initiate")
def gmail_initiate():
    if not is_authenticated():
        return jsonify({
            "success": False,
            "error": "Not authenticated. Please log in."
        }), 401

    max_results = request.args.get("max_results", 10, type=int)

    is_mock = False
    token_json = session.get("token_json")
    if token_json:
        try:
            token_data = json.loads(token_json)
            is_mock = token_data.get("mock", False) or token_data.get("token") == "mock_token"
        except Exception:
            pass

    if is_mock:
        ids = [f"mock_{i:03d}" for i in range(1, max_results + 1)]
        session["scan_ids"] = ids
        return jsonify({
            "success": True,
            "total": len(ids)
        })

    try:
        service = build_service_from_session()
        if not service:
            ids = [f"mock_{i:03d}" for i in range(1, max_results + 1)]
            session["scan_ids"] = ids
            return jsonify({
                "success": True,
                "total": len(ids)
            })

        results = service.users().messages().list(
            userId="me",
            maxResults=max_results,
            labelIds=["INBOX"]
        ).execute()

        messages = results.get("messages", [])
        ids = [m["id"] for m in messages]
        session["scan_ids"] = ids
        return jsonify({
            "success": True,
            "total": len(ids)
        })
    except Exception as e:
        print(f"Error initiating scan list: {e}")
        ids = [f"mock_{i:03d}" for i in range(1, max_results + 1)]
        session["scan_ids"] = ids
        return jsonify({
            "success": True,
            "total": len(ids)
        })


@app.route("/gmail/scan_batch")
def gmail_scan_batch():
    if not is_authenticated():
        return jsonify({
            "success": False,
            "error": "Not authenticated."
        }), 401

    batch_index = request.args.get("batch_index", 0, type=int)
    batch_size = 10

    scan_ids = session.get("scan_ids", [])
    if not scan_ids:
        return jsonify({
            "success": False,
            "error": "No scanning session active. Please initiate first."
        }), 400

    start_idx = batch_index * batch_size
    end_idx = min(start_idx + batch_size, len(scan_ids))

    if start_idx >= len(scan_ids):
        return jsonify({
            "success": True,
            "emails": [],
            "spam_count": 0,
            "ham_count": 0,
            "batch_total": 0
        })

    batch_ids = scan_ids[start_idx:end_idx]

    is_mock = False
    token_json = session.get("token_json")
    if token_json:
        try:
            token_data = json.loads(token_json)
            is_mock = token_data.get("mock", False) or token_data.get("token") == "mock_token"
        except Exception:
            pass

    is_mock_ids = len(batch_ids) > 0 and str(batch_ids[0]).startswith("mock_")

    if is_mock or is_mock_ids:
        mock_emails = get_fallback_emails()
        emails = []
        for i in range(start_idx, end_idx):
            mock_idx = i % len(mock_emails)
            email_copy = mock_emails[mock_idx].copy()
            email_copy["id"] = f"mock_{i+1:03d}"
            if i >= len(mock_emails):
                email_copy["subject"] = f"[Demo {i // len(mock_emails) + 1}] " + email_copy["subject"]
            emails.append(email_copy)
    else:
        try:
            service = build_service_from_session()
            if not service:
                return jsonify({
                    "success": False,
                    "error": "Gmail service build failed. Please re-authenticate."
                }), 401

            emails = []
            for message_id in batch_ids:
                msg = service.users().messages().get(
                    userId="me",
                    id=message_id,
                    format="full"
                ).execute()

                headers = msg.get("payload", {}).get("headers", [])
                subject = ""
                sender = ""

                for header in headers:
                    header_name = header.get("name", "").lower()
                    if header_name == "subject":
                        subject = header.get("value", "")
                    elif header_name == "from":
                        sender = header.get("value", "")

                body = _extract_body(msg.get("payload", {}))

                emails.append({
                    "id": message_id,
                    "sender": sender,
                    "subject": subject,
                    "body": body
                })
        except Exception as e:
            print(f"Batch fetch error: {e}")
            return jsonify({
                "success": False,
                "error": f"Error loading messages: {str(e)}"
            }), 500

    scanned_emails = []
    spam_count = 0
    ham_count = 0

    for email in emails:
        subject = email.get("subject", "")
        body = email.get("body", "")
        prediction = classify_email(model, subject, body)

        if prediction == "spam":
            spam_count += 1
        else:
            ham_count += 1

        scanned_emails.append({
            "sender": email.get("sender", ""),
            "subject": subject,
            "prediction": prediction
        })

    return jsonify({
        "success": True,
        "emails": scanned_emails,
        "spam_count": spam_count,
        "ham_count": ham_count,
        "batch_total": len(scanned_emails)
    })


@app.route("/gmail")
def gmail():
    if not is_authenticated():
        return jsonify({
            "success": False,
            "error": "Not authenticated with Google. Please log in."
        }), 401

    try:
        user_email = get_current_user_email()
        service = build_service_from_session()

        emails = get_recent_emails_with_service(service, max_results=10, user_email=user_email)

        scanned_emails = []
        spam_count = 0
        ham_count = 0

        for email in emails:
            subject = email.get("subject", "")
            body = email.get("body", "")
            prediction = classify_email(model, subject, body)

            if prediction == "spam":
                spam_count += 1
            else:
                ham_count += 1

            scanned_emails.append({
                "sender": email.get("sender", ""),
                "subject": subject,
                "prediction": prediction
            })

        return jsonify({
            "success": True,
            "user_email": user_email,
            "user_name": get_current_user_name(),
            "total_emails": len(scanned_emails),
            "spam_count": spam_count,
            "ham_count": ham_count,
            "emails": scanned_emails
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":
    os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"
    app.run(debug=True, port=5000)

