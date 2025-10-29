import streamlit as st
import pandas as pd
import numpy as np
import google.generativeai as genai
import traceback
import re
import os
import logging
from twilio.rest import Client

from dotenv import load_dotenv
from datetime import datetime
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
# Load environment variables
load_dotenv()

# ---------------------- CONFIG --------------------------
st.set_page_config(page_title="ChurnGuard AI Agent", page_icon="📊", layout="wide")

# ---------------------- HELPERS --------------------------
@st.cache_data
def preprocess_csv(uploaded_file) -> pd.DataFrame:
    """Load and preprocess uploaded CSV file"""
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.str.strip()

    # Convert numeric strings
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                df[col] = pd.to_numeric(df[col], errors="ignore")
            except:
                pass

    # Fill missing values
    for col in df.select_dtypes(include=["number"]).columns:
        if df[col].isna().any():
            df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].isna().any():
            df[col].fillna("", inplace=True)
    return df


def sanitize_code(code: str) -> str:
    """Extract valid Python expression from LLM response"""
    match = re.search(r"```(?:python)?\s*(.*?)```", code, re.DOTALL)
    if match:
        code = match.group(1).strip()
    code = code.strip('`').strip()
    lines = [l.strip() for l in code.split("\n") if l.strip() and not l.strip().startswith("#")]
    if lines:
        code = lines[0]
    code = code.strip('`').split("#")[0].strip()
    return code


def build_chat_context(messages, max_turns=3):
    """Build chat context from last few turns"""
    if not messages:
        return "No previous chat history."
    recent_msgs = messages[-(max_turns * 2):]
    lines = []
    for msg in recent_msgs:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def generate_pandas_query(query: str, df: pd.DataFrame, model) -> tuple:
    """Generate pandas query from natural language"""
    schema = "\n".join([f"- {col} ({dtype})" for col, dtype in df.dtypes.items()])
    chat_context = build_chat_context(st.session_state.get("messages", []))
    prompt = f"""
You are a Python data analyst helping the user filter or query data.

Chat history:
{chat_context}

DataFrame schema:
{schema}

Sample data (first 3 rows):
{df.head(3).to_string()}

User question: {query}

Return ONLY a single-line pandas expression that answers this.
Examples:
- df[df['churn'] > 0.8]
- df[df['age'] < 30]
- df[(df['status'] == 'active') & (df['days_since_purchase'] > 90)]
"""
    response = model.generate_content(prompt)
    code = sanitize_code(response.text)
    return code, response.text


def safe_eval(expr: str, df: pd.DataFrame):
    """Safely evaluate a pandas expression"""
    safe_builtins = {
        "len": len, "sum": sum, "min": min, "max": max, "round": round,
        "abs": abs, "list": list, "dict": dict, "int": int, "float": float,
        "str": str, "bool": bool
    }
    allowed = {"df": df, "pd": pd, "np": np}

    if any(kw in expr for kw in ["os.", "sys.", "open(", "eval", "exec", "__import__"]):
        raise ValueError("⚠️ Unsafe code detected and blocked.")
    return eval(expr, {"__builtins__": safe_builtins}, allowed)


def execute_and_summarize(query: str, df: pd.DataFrame, model) -> dict:
    """Complete query execution pipeline"""
    try:
        code, raw = generate_pandas_query(query, df, model)
        result = safe_eval(code, df)

        if isinstance(result, (pd.DataFrame, pd.Series)):
            result_str = result.head(10).to_string()
        else:
            result_str = str(result)

        summary_prompt = f"""User asked: "{query}"
Code executed: {code}
Result: {result_str}

Explain in 1-2 sentences what this result means."""
        summary = model.generate_content(summary_prompt).text

        return {"success": True, "code": code, "result": result, "summary": summary, "error": None}
    except Exception as e:
        return {
            "success": False,
            "code": code if 'code' in locals() else "N/A",
            "result": None,
            "summary": None,
            "error": f"Error: {str(e)}\n\n{traceback.format_exc()}"
        }


# ---------------------- CAMPAIGN FUNCTIONS --------------------------

def send_call_campaign(targets_df, phone_col, message_text="Hello! We value you as our customer. Please check your messages for a special offer."):
    """
    Make voice calls using Twilio and deliver a spoken message (Text-to-Speech).
    """
    try:
        account_sid = os.getenv("TWILIO_ACCOUNT_SID")
        auth_token = os.getenv("TWILIO_AUTH_TOKEN")
        from_phone = os.getenv("TWILIO_PHONE_NUMBER")

        if not all([account_sid, auth_token, from_phone]):
            logger.error("❌ Missing Twilio credentials in .env file")
            return {"success": False, "sent": 0, "failed": 0, "error": "Missing Twilio credentials"}

        client = Client(account_sid, auth_token)

        sent_count, failed_count = 0, 0
        failed_details = []

        # Default message to play
        twiml_url = f"http://twimlets.com/message?Message%5B0%5D={message_text.replace(' ', '+')}"

        for _, row in targets_df.iterrows():
            try:
                phone = str(row.get(phone_col, "")).strip().replace(" ", "").replace("-", "")
                if phone.startswith("+91"):
                    phone = phone[3:]
                if not re.fullmatch(r"\d{10}", phone):
                    failed_count += 1
                    failed_details.append(f"Invalid phone: {phone}")
                    continue

                call = client.calls.create(
                    twiml=f'<Response><Say>{message_text}</Say></Response>',
                    to=f"+91{phone}",
                    from_=from_phone
                )

                logger.info(f"📞 Call placed to {phone} (SID: {call.sid})")
                sent_count += 1

            except Exception as e:
                failed_count += 1
                failed_details.append(f"{phone}: {e}")
                logger.error(f"❌ Failed to call {phone}: {e}")

        return {
            "success": True,
            "sent": sent_count,
            "failed": failed_count,
            "details": failed_details[:10]
        }

    except Exception as e:
        logger.critical(f"❌ Call campaign failed: {e}")
        return {"success": False, "sent": 0, "failed": len(targets_df), "error": str(e)}

#----------------------------
def send_sms_campaign(targets_df, phone_col, name_col=None):
    """Send SMS campaign using Twilio with proper validation, logging, and personalization."""
    try:
        # Twilio credentials
        account_sid = os.getenv("TWILIO_ACCOUNT_SID")
        auth_token = os.getenv("TWILIO_AUTH_TOKEN")
        from_phone = os.getenv("TWILIO_PHONE_NUMBER")

        if not all([account_sid, auth_token, from_phone]):
            logger.error("❌ Missing Twilio credentials.")
            return {"success": False, "sent": 0, "failed": 0, "error": "Missing Twilio credentials in .env file"}

        client = Client(account_sid, auth_token)

        sent_count = 0
        failed_count = 0
        failed_details = []

        # Default SMS message (unchangeable)
        default_message = "🎁 Hi! We miss you! As a valued customer, here's an EXCLUSIVE 30% OFF just for you. Use code: COMEBACK30. Valid for 48 hours only!"

        for idx, row in targets_df.iterrows():
            try:
                # Use default message
                message = default_message
                
                # Personalize with name if available
                if name_col and name_col in targets_df.columns:
                    name = str(row.get(name_col, "Customer"))
                    # Replace "Hi!" with "Hi {name}!"
                    message = message.replace("Hi!", f"Hi {name}!")

                # --- Validate phone number ---
                phone = str(row.get(phone_col, "")).strip().replace(" ", "").replace("-", "")
                if phone.startswith("+91"):
                    phone = phone[3:]
                if not re.fullmatch(r"\d{10}", phone):
                    logger.warning(f"⚠️ Skipping invalid phone number: {phone}")
                    failed_count += 1
                    failed_details.append(f"Invalid phone: {phone}")
                    continue

                # --- Send SMS ---
                message_obj = client.messages.create(
                    body=message,
                    from_=from_phone,
                    to=f"+91{phone}"
                )

                logger.info(f"✅ Sent to {phone} (SID: {message_obj.sid})")
                sent_count += 1

            except Exception as e:
                failed_count += 1
                failed_details.append(f"{phone}: {str(e)}")
                logger.error(f"❌ Failed to send to {phone}: {e}")

        logger.info(f"📊 Campaign complete — Sent: {sent_count}, Failed: {failed_count}")

        return {
            "success": True,
            "sent": sent_count,
            "failed": failed_count,
            "details": failed_details[:10]
        }

    except Exception as e:
        logger.critical(f"❌ Campaign failed: {e}")
        return {"success": False, "sent": 0, "failed": len(targets_df), "error": str(e)}
    
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv

load_dotenv()
def send_email_campaign(targets_df: pd.DataFrame, email_col: str = None, name_col: str = None):
    """
    Send personalized emails using Gmail SMTP with App Password authentication.
    ⚙️ Modified for testing: sends all emails to a fixed address (sivaneshwarandr@gmail.com)
    """

    EMAIL_USER = os.getenv("EMAIL_HOST_USER")
    EMAIL_PASS = os.getenv("EMAIL_HOST_PASSWORD")
    SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
    SMTP_PORT = int(os.getenv("SMTP_PORT", 465))

    # --- Static email address for testing ---
    TO_EMAIL = "sivaneshwarandr@gmail.com"

    # --- Credential check ---
    if not EMAIL_USER or not EMAIL_PASS:
        logger.critical("❌ Missing email credentials in .env")
        return {"success": False, "error": "Missing email credentials in .env"}

    sent_count, failed_count = 0, 0
    failed_details = []

    try:
        logger.info(f"📡 Connecting securely to {SMTP_SERVER}:{SMTP_PORT}...")
        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT, timeout=30) as server:
            server.login(EMAIL_USER, EMAIL_PASS)
            logger.info("✅ Logged into SMTP server successfully")

            for _, row in targets_df.iterrows():
                try:
                    # --- For testing: use a fixed address instead of dataset emails ---
                    email = TO_EMAIL

                    
                    

                    name = str(row.get(name_col, "Valued Customer")) if name_col else "Valued Customer"

                    msg = MIMEMultipart("alternative")
                    msg["Subject"] = "We Miss You! Exclusive Offer Inside 🎁"
                    msg["From"] = EMAIL_USER
                    msg["To"] = email

                    html_content = f"""
                    <html>
                        <body style="font-family: Arial, sans-serif; color: #333;">
                            <p>Hi {name},</p>
                            <p>We miss you! Get <b>40% OFF</b> using code <b>WELCOME40</b>!</p>
                            <p>Best,<br>Your ChurnGuard Team</p>
                        </body>
                    </html>
                    """

                    msg.attach(MIMEText(html_content, "html"))

                    server.send_message(msg)
                    sent_count += 1
                    logger.info(f"✅ Test email sent to {email}")

                except Exception as e:
                    failed_count += 1
                    failed_details.append(f"{TO_EMAIL}: {e}")
                    logger.error(f"❌ Failed to send to {TO_EMAIL}: {e}")

        logger.info(f"📊 Campaign complete — Sent: {sent_count}, Failed: {failed_count}")
        return {
            "success": True,
            "sent": sent_count,
            "failed": failed_count,
            "details": failed_details
        }

    except Exception as e:
        logger.critical(f"❌ Email campaign failed: {e}")
        return {"success": False, "error": str(e)}

# ---------------------- SIDEBAR --------------------------
def render_sidebar():
    """Render sidebar for data upload"""
    with st.sidebar:
        st.header("⚙️ Setup")
        
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            st.error("❌ GEMINI_API_KEY missing")
            st.info("Add to .env file")
            return None

        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-2.5-flash")
            st.success("✅ API Ready")
        except Exception as e:
            st.error(f"❌ {e}")
            return None

        st.divider()
        uploaded_file = st.file_uploader("📂 Upload CSV", type=["csv"])
        
        if uploaded_file:
            df = preprocess_csv(uploaded_file)
            st.session_state.df = df
            st.session_state.model = model
            st.success(f"✅ {len(df)} rows loaded")
            
            with st.expander("📋 Preview"):
                st.dataframe(df.head(10), use_container_width=True)

        st.divider()
        
        if "messages" in st.session_state and st.session_state.messages:
            if st.button("🗑️ Clear Chat"):
                st.session_state.messages = []
                st.rerun()

        return st.session_state.get("model", None)


# ---------------------- CHAT HISTORY --------------------------
def render_chat_history():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "code" in message:
                with st.expander("🔍 Code"):
                    st.code(message["code"], language="python")
            if "result" in message and message["result"] is not None:
                result_str = str(message["result"])
                if len(result_str) > 500:
                    st.info(f"**Result:** {result_str[:500]}...")
                else:
                    st.info(f"**Result:** {message['result']}")


# ---------------------- CHAT HANDLER --------------------------
def handle_user_query(prompt: str, model):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("🤔 Analyzing..."):
            response = execute_and_summarize(prompt, st.session_state.df, model)
        
        if response["success"]:
            st.markdown(response["summary"])
            
            with st.expander("🔍 View Code"):
                st.code(response["code"], language="python")
            
            if isinstance(response["result"], (pd.DataFrame, pd.Series)):
                st.dataframe(response["result"], use_container_width=True)
            else:
                st.info(f"**Result:** {response['result']}")
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": response["summary"],
                "code": response["code"],
                "result": str(response["result"])[:500]
            })
        else:
            st.error(response["error"])
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"❌ {response['error']}"
            })


# ---------------------- CAMPAIGN SECTIONS --------------------------
def render_campaigns():
    """Render campaign sections in main page"""
    st.divider()
    st.subheader("🚀 Launch Campaigns")

    df = st.session_state.df
    model = st.session_state.model

    # Campaign type selection
    campaign_type = st.radio(
        "Select Campaign Type",
        ["📱 SMS Campaign", "📧 Email Campaign", "📞 Call Campaign"],  # 📞 Added new option
        horizontal=True,
        key="campaign_type"
    )

    # --- Route to appropriate campaign renderer ---
    if campaign_type == "📱 SMS Campaign":
        render_sms_campaign(df, model)
    elif campaign_type == "📧 Email Campaign":
        render_email_campaign(df, model)
    elif campaign_type == "📞 Call Campaign":
        render_call_campaign(df, model)  # 📞 Added new handler

def render_call_campaign(df, model):
    """Render the Automated Call Campaign interface."""
    import streamlit as st
    from datetime import datetime

    with st.container():
        st.markdown("### 📞 Customer Reminder Call Campaign")

        # --- Campaign Overview ---
        st.info(
            "📢 This campaign will automatically call customers using Twilio's voice feature "
            "and deliver a default reminder message."
        )

        # --- Default Reminder Message ---
        reminder_message = (
            "Hello! This is a friendly reminder from ChurnGuard AI. "
            "We noticed you haven't engaged recently. "
            "We value your time and loyalty — please check your email or messages for a special offer. "
            "Thank you and have a great day!"
        )

        st.success("✅ Default Reminder Message:")
        st.write(f"🗣️ *{reminder_message}*")

        # --- Target Query Section ---
        st.markdown("#### 🎯 Select Target Customers")
        target_query = st.text_input(
            "Enter Targeting Condition",
            placeholder="e.g., churn_probability > 0.8",
            key="call_target"
        )

        # --- Validate phone column ---
        phone_col = "PhoneNo"
        if phone_col not in df.columns:
            st.error("❌ The dataset must include a 'PhoneNo' column.")
            return

        # --- Buttons ---
        col1, col2 = st.columns([1, 1])

        # ------------------------
        # 🔍 PREVIEW TARGETS
        # ------------------------
        with col1:
            if st.button("🔍 Preview Customers", key="call_preview_btn", use_container_width=True):
                if not target_query:
                    st.warning("⚠️ Please enter a targeting condition.")
                    return

                try:
                    code, _ = generate_pandas_query(target_query, df, model)
                    result = safe_eval(code, df)
                    if isinstance(result, pd.Series):
                        result = df[result]
                    st.session_state.call_targets = result

                    st.success(f"✅ Found {len(result)} target customers.")
                    with st.expander("📋 View Target List"):
                        st.dataframe(result[[phone_col]].head(20))

                except Exception as e:
                    st.error(f"❌ Query Error: {e}")

        # ------------------------
        # ☎️ START CALLS
        # ------------------------
        with col2:
            if st.button("📞 Start Reminder Calls", type="primary", key="call_send_btn", use_container_width=True):
                if "call_targets" not in st.session_state:
                    st.warning("⚠️ Please preview the target customers first.")
                    return

                with st.spinner("📞 Placing reminder calls... Please wait ⏳"):
                    result = send_call_campaign(st.session_state.call_targets, phone_col, reminder_message)

                    if result["success"]:
                        st.success(f"✅ Calls successfully placed to {result['sent']} customers.")

                        if result.get("failed", 0) > 0:
                            with st.expander("⚠️ Failed Calls"):
                                for d in result["details"]:
                                    st.text(d)

                        # Log campaign activity
                        if "campaign_logs" not in st.session_state:
                            st.session_state.campaign_logs = []

                        st.session_state.campaign_logs.append({
                            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "type": "Call",
                            "targets": len(st.session_state.call_targets),
                            "sent": result["sent"],
                            "failed": result["failed"],
                            "status": "✅ Success",
                            "query": target_query
                        })
                    else:
                        st.error(f"❌ Call campaign failed: {result.get('error', 'Unknown error')}")
                    
def render_sms_campaign(df, model):
    """Render SMS campaign interface"""
    with st.container():
        st.markdown("#### 📱 SMS Campaign")
        
        # Default message
        st.info("📝 **Default Message:** 🎁 Hi! We miss you! As a valued customer, here's an EXCLUSIVE 30% OFF just for you. Use code: COMEBACK30. Valid for 48 hours only!")

        # Target condition input
        target_query = st.text_input(
            "🎯 Target Customers",
            placeholder="e.g., churn_probability > 0.8",
            key="sms_target"
        )

        # ✅ FIXED PHONE COLUMN
        phone_col = "PhoneNo"
        if phone_col not in df.columns:
            st.error("❌ 'PhoneNo' column not found in dataset.")
            return
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            if st.button("🔍 Preview", key="sms_preview_btn", use_container_width=True):
                if target_query:
                    with st.spinner("Finding targets..."):
                        try:
                            code, _ = generate_pandas_query(target_query, df, model)
                            result = safe_eval(code, df)
                            if isinstance(result, pd.Series):
                                result = df[result]
                            st.session_state.sms_targets = result
                            st.success(f"✅ Found {len(result)} targets")
                            with st.expander("View Targets"):
                                st.dataframe(result.head(20))
                        except Exception as e:
                            st.error(f"Error: {e}")
                else:
                    st.warning("Enter target criteria")
        
        with col2:
            if st.button("📲 Send SMS", type="primary", key="sms_send_btn", use_container_width=True):
                if "sms_targets" not in st.session_state:
                    st.warning("Preview targets first")
                else:
                    with st.spinner("Sending..."):
                        result = send_sms_campaign(
                            st.session_state.sms_targets,
                            phone_col
                        )
                        if result["success"]:
                            st.success(f"✅ Sent to {result['sent']} customers!")
                            
                            # Show failed details if any
                            if result.get('details') and result['failed'] > 0:
                                with st.expander(f"⚠️ View {result['failed']} Failed Messages"):
                                    for detail in result['details']:
                                        st.text(detail)
                            
                            # Log campaign
                            if "campaign_logs" not in st.session_state:
                                st.session_state.campaign_logs = []
                            st.session_state.campaign_logs.append({
                                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "type": "SMS",
                                "targets": len(st.session_state.sms_targets),
                                "sent": result['sent'],
                                "failed": result['failed'],
                                "status": "✅ Success",
                                "query": target_query
                            })
                        else:
                            st.error(f"Failed: {result.get('error', 'Unknown error')}")

# ===================== 📧 EMAIL CAMPAIGN =====================


def render_email_campaign(df, model):
    """Render the Email Campaign interface."""
    with st.container():
        st.markdown("### 📧 Email Campaign")

        # --- Default Preview ---
        st.info(
            "💌 **Default Email Content:**\n"
            "**Subject:** *We Miss You! Exclusive Offer Inside 🎁*\n\n"
            "**Body:** Personalized message with customer name and a 40% discount offer."
        )

        # --- Target Query Section ---
        col1, col2 = st.columns([2, 1])

        with col1:
            target_query = st.text_input(
                "🎯 Target Customers",
                placeholder="e.g., churn_probability > 0.8",
                key="email_target"
            )

        # --- Email Column Validation ---
        with col2:
            email_col = "Email"
            if email_col not in df.columns:
                st.error("❌ The dataset must include an 'Email' column.")
                return

        # --- Action Buttons ---
        col1, col2, col3 = st.columns([1, 1, 2])

        # ----------------------------
        # 📍 PREVIEW TARGET CUSTOMERS
        # ----------------------------
        with col1:
            if st.button("🔍 Preview", key="email_preview_btn", use_container_width=True):
                if not target_query:
                    st.warning("⚠️ Please enter a targeting condition first.")
                    return

                try:
                    # Generate filter code
                    code, _ = generate_pandas_query(target_query, df, model)
                    result = safe_eval(code, df)

                    # Convert boolean Series to filtered DataFrame
                    if isinstance(result, pd.Series):
                        result = df[result]

                    st.session_state.email_targets = result
                    st.success(f"✅ Found {len(result)} target customers.")

                    with st.expander("📋 View Targeted Email List"):
                        st.dataframe(result[[email_col]].head(20))

                except Exception as e:
                    st.error(f"⚠️ Query Error: {e}")

        # ----------------------------
        # ✉️ SEND EMAILS
        # ----------------------------
        with col2:
            if st.button("📨 Send Emails", type="primary", key="email_send_btn", use_container_width=True):
                if "email_targets" not in st.session_state:
                    st.warning("⚠️ Please preview the target customers first.")
                    return

                with st.spinner("📤 Sending emails... Please wait ⏳"):
                    result = send_email_campaign(st.session_state.email_targets, email_col)

                    # --- Success ---
                    if result.get("success"):
                        st.success(f"✅ Sent to {result['sent']} customers successfully!")

                        # Show failed emails if any
                        if result.get("failed", 0) > 0:
                            with st.expander(f"⚠️ {result['failed']} Failed Emails"):
                                for detail in result.get("details", []):
                                    st.text(detail)

                        # --- Log campaign activity ---
                        if "campaign_logs" not in st.session_state:
                            st.session_state.campaign_logs = []

                        st.session_state.campaign_logs.append({
                            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "type": "Email",
                            "targets": len(st.session_state.email_targets),
                            "sent": result['sent'],
                            "failed": result['failed'],
                            "status": "✅ Success",
                            "query": target_query
                        })

                    # --- Failure ---
                    else:
                        error_msg = result.get("error", "Unknown error occurred")
                        st.error(f"❌ Failed to send emails: {error_msg}")


# ---------------------- MONITOR SECTION --------------------------
def render_monitor():
    """Render monitoring dashboard with logs and analytics"""
    st.subheader("📊 Campaign Monitor & Logs")
    
    # Campaign Summary Cards
    if "campaign_logs" in st.session_state and st.session_state.campaign_logs:
        logs = st.session_state.campaign_logs
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_campaigns = len(logs)
            st.metric("🚀 Total Campaigns", total_campaigns)
        
        with col2:
            total_sent = sum(log.get("sent", 0) for log in logs)
            st.metric("📤 Total Sent", f"{total_sent:,}")
        
        with col3:
            sms_campaigns = len([l for l in logs if l.get("type") == "SMS"])
            st.metric("📱 SMS Campaigns", sms_campaigns)
        
        with col4:
            email_campaigns = len([l for l in logs if l.get("type") == "Email"])
            st.metric("📧 Email Campaigns", email_campaigns)
        
        st.divider()
        
        # Detailed logs table
        st.markdown("### 📜 Campaign History")
        
        # Convert logs to DataFrame with more details
        logs_data = []
        for i, log in enumerate(logs, 1):
            logs_data.append({
                "ID": i,
                "Time": log.get("time", "N/A"),
                "Type": log.get("type", "N/A"),
                "Targets": log.get("targets", log.get("sent", 0)),
                "Sent": log.get("sent", 0),
                "Failed": log.get("failed", 0),
                "Status": log.get("status", "✅ Success"),
                "Query": log.get("query", "N/A")[:50] + "..." if len(log.get("query", "")) > 50 else log.get("query", "N/A")
            })
        
        logs_df = pd.DataFrame(logs_data)
        
        # Display with filtering options
        col1, col2 = st.columns([1, 3])
        with col1:
            filter_type = st.selectbox("Filter by Type", ["All", "SMS", "Email"], key="log_filter")
        
        if filter_type != "All":
            filtered_df = logs_df[logs_df["Type"] == filter_type]
        else:
            filtered_df = logs_df
        
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)
        
        # Export logs
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            if st.button("📥 Export Logs", use_container_width=True):
                csv = filtered_df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"campaign_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        
        with col2:
            if st.button("🗑️ Clear Logs", use_container_width=True):
                if st.session_state.get("confirm_clear"):
                    st.session_state.campaign_logs = []
                    st.session_state.confirm_clear = False
                    st.success("Logs cleared!")
                    st.rerun()
                else:
                    st.session_state.confirm_clear = True
                    st.warning("Click again to confirm")
        
        st.divider()
        
        # Performance insights
        st.markdown("### 📈 Campaign Performance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Success Rate")
            total_attempted = sum(log.get("sent", 0) + log.get("failed", 0) for log in logs)
            success_rate = (total_sent / total_attempted * 100) if total_attempted > 0 else 0
            st.progress(success_rate / 100)
            st.metric("Success Rate", f"{success_rate:.1f}%")
        
        with col2:
            st.markdown("#### Recent Activity")
            recent_logs = logs[-5:]
            for log in reversed(recent_logs):
                status_icon = "✅" if log.get("status") != "Failed" else "❌"
                st.text(f"{status_icon} {log.get('type')} - {log.get('sent', 0)} sent - {log.get('time')}")
        
        st.divider()
        
        # Campaign breakdown
        st.markdown("### 📊 Campaign Breakdown")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### By Type")
            type_counts = {"SMS": sms_campaigns, "Email": email_campaigns}
            for ctype, count in type_counts.items():
                percentage = (count / total_campaigns * 100) if total_campaigns > 0 else 0
                st.write(f"**{ctype}**: {count} ({percentage:.0f}%)")
                st.progress(percentage / 100)
        
        with col2:
            st.markdown("#### Messages Sent Over Time")
            time_data = {}
            for log in logs:
                date = log.get("time", "").split()[0]
                if date:
                    time_data[date] = time_data.get(date, 0) + log.get("sent", 0)
            
            if time_data:
                for date, count in sorted(time_data.items())[-7:]:  # Last 7 days
                    st.write(f"**{date}**: {count:,} messages")
    
    else:
        st.info("📭 No campaigns logged yet. Launch your first campaign to see monitoring data!")
        st.markdown("""
        ### What you'll see here:
        - 📊 Real-time campaign metrics
        - 📜 Detailed campaign history
        - 📈 Performance analytics
        - 📥 Export logs to CSV
        - 🔍 Filter and search logs
        """)


# ---------------------- MAIN APP --------------------------
def main():
    st.title("📊 ChurnGuard – AI Agent")
    st.markdown("**Upload data, ask questions, and launch retention campaigns**")

    model = render_sidebar()
    
    if model is None:
        st.warning("⚠️ Configure API key in sidebar")
        return

    if "df" not in st.session_state:
        st.info("👈 Upload CSV to get started")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("### 🤖 AI Assistant")
            st.markdown("Ask questions about your data in plain English")
        with col2:
            st.markdown("### 📱 SMS Campaigns")
            st.markdown("Target customers with personalized messages")
        with col3:
            st.markdown("### 📧 Email Campaigns")
            st.markdown("Send retention emails to specific segments")
        return

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Quick Stats
    df = st.session_state.df
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Records", f"{len(df):,}")
    with col2:
        st.metric("📋 Columns", len(df.columns))
    with col3:
        campaigns = len(st.session_state.get("campaign_logs", []))
        st.metric("🚀 Campaigns", campaigns)
    with col4:
        if "campaign_logs" in st.session_state:
            total_sent = sum(log["sent"] for log in st.session_state.campaign_logs)
            st.metric("📤 Messages Sent", f"{total_sent:,}")
        else:
            st.metric("📤 Messages Sent", "0")

    # Tabs for different sections
    tab1, tab2, tab3 = st.tabs(["💬 Chat Assistant", "🚀 Campaigns", "📊 Monitor"])
    
    with tab1:
        render_chat_history()
        if prompt := st.chat_input("Ask about your data..."):
            handle_user_query(prompt, model)
    
    with tab2:
        render_campaigns()
    
    with tab3:
        render_monitor()


if __name__ == "__main__":
    main()


#*******************************

# config/settings.py
# ============================================================
# 🧠 ChurnGuard AI Agent Platform - Main Entry
# ------------------------------------------------------------
# Version: 1.0.0
# Author: Sivaneshwaran D R
# Description:
#   Streamlit launcher that integrates campaign modules:
#   SMS, Email, and Voice Call campaigns.
# ============================================================

# import streamlit as st
# import pandas as pd
# from datetime import datetime
# from campaigns.sms_campaign import render_sms_campaign
# from campaigns.email_campaign import render_email_campaign
# from campaigns.voice_campaign import render_call_campaign
# from config.settings import load_env

# # ------------------------------------------------------------
# # 🔧 App Initialization
# # ------------------------------------------------------------
# load_env()

# st.set_page_config(
#     page_title="ChurnGuard AI Agent Platform",
#     page_icon="🤖",
#     layout="wide"
# )

# # ------------------------------------------------------------
# # 🧩 Session Initialization
# # ------------------------------------------------------------
# if "df" not in st.session_state:
#     st.session_state.df = pd.DataFrame()
# if "model" not in st.session_state:
#     st.session_state.model = None
# if "campaign_logs" not in st.session_state:
#     st.session_state.campaign_logs = []

# # ------------------------------------------------------------
# # 🏁 Main App
# # ------------------------------------------------------------
# def main():
#     st.title("🚀 ChurnGuard AI Agent Platform")
#     st.caption("Smart customer engagement powered by AI and automation.")

#     st.divider()
#     st.subheader("📊 Dataset Overview")

#     uploaded_file = st.file_uploader("📂 Upload your customer dataset (CSV)", type=["csv"])
#     if uploaded_file:
#         st.session_state.df = pd.read_csv(uploaded_file)
#         st.success(f"✅ Loaded {len(st.session_state.df)} records.")
#         st.dataframe(st.session_state.df.head(10))

#     # ----------------------------------------
#     # Campaign Type Selection
#     # ----------------------------------------
#     if not st.session_state.df.empty:
#         st.divider()
#         st.subheader("🎯 Launch Campaigns")

#         campaign_type = st.radio(
#             "Select Campaign Type",
#             ["📱 SMS Campaign", "📧 Email Campaign", "📞 Call Campaign"],
#             horizontal=True,
#             key="campaign_type"
#         )

#         if campaign_type == "📱 SMS Campaign":
#             render_sms_campaign(st.session_state.df, st.session_state.model)
#         elif campaign_type == "📧 Email Campaign":
#             render_email_campaign(st.session_state.df, st.session_state.model)
#         elif campaign_type == "📞 Call Campaign":
#             render_call_campaign(st.session_state.df, st.session_state.model)
#     else:
#         st.info("📋 Please upload a dataset to begin.")

#     # ----------------------------------------
#     # Campaign Logs Section
#     # ----------------------------------------
#     if st.session_state.campaign_logs:
#         st.divider()
#         st.subheader("🧾 Campaign Logs")
#         st.dataframe(pd.DataFrame(st.session_state.campaign_logs))


# # ------------------------------------------------------------
# # 🚀 Run App
# # ------------------------------------------------------------
# if __name__ == "__main__":
#     main()
