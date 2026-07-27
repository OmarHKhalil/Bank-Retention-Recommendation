import streamlit as st
import pandas as pd
from typing import List

st.set_page_config(page_title="AI-Powered Bank Retention System", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #07111f 0%, #0f1f33 45%, #16263d 100%);
        color: #f7f9fc;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    h1, h2, h3, h4, label, .stTextInput>label, .stSelectbox>label, .stNumberInput>label {
        color: #f7f9fc !important;
    }
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
        background-color: #142235;
        color: #f7f9fc;
        border: 1px solid #37506b;
    }
    .stButton>button {
        background: linear-gradient(90deg, #2f80ed, #56ccf2);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    .stDownloadButton>button {
        background: linear-gradient(90deg, #198754, #20c997);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    .stMetric {
        background-color: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 10px;
        padding: 0.7rem;
    }
    .st-expander {
        background-color: rgba(15, 31, 51, 0.75);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AI-Powered Bank Retention & Product Recommendation System")

with st.sidebar:
    st.header("Options")
    uploaded_file = st.file_uploader("Upload customer CSV file", type=["csv"]) 

try:
    import main
    from main import CustomerData
    MAIN_AVAILABLE = True
except Exception:
    MAIN_AVAILABLE = False


def run_predictions(rows):
    results = []
    for row in rows:
        try:
            if MAIN_AVAILABLE:
                data = CustomerData(**row)
                resp = main.predict_logic(data)
            else:
                raise RuntimeError("Module main unavailable. Please make sure main.py exists and loads correctly.")
            results.append(resp)
        except Exception as e:
            results.append({
                "churn_probability": None,
                "status": "error",
                "recommendations": [],
                "action": "error",
                "notification_messages": [str(e)]
            })
    return results


def to_int(value, default=0):
    try:
        return int(float(value))
    except Exception:
        return default


def to_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


PRODUCT_OPTIONS = [
    ("Current Account", "has_ind_cco_fin_ult1"),
    ("Payroll Account", "has_ind_cno_fin_ult1"),
    ("Junior Account", "has_ind_ctju_fin_ult1"),
    ("Particular Plus", "has_ind_ctma_fin_ult1"),
    ("Particular Account", "has_ind_ctop_fin_ult1"),
    ("Stored Benefit", "has_ind_ctpp_fin_ult1"),
    ("Long-term Deposit", "has_ind_dela_fin_ult1"),
    ("E-Account", "has_ind_ecue_fin_ult1"),
    ("Investment Funds", "has_ind_fond_fin_ult1"),
    ("Taxes and Dues", "has_ind_reca_fin_ult1"),
    ("Credit Card", "has_ind_tjcr_fin_ult1"),
    ("Payroll Service", "has_ind_nomina_ult1"),
    ("Pensions Plan", "has_ind_nom_pens_ult1"),
    ("Direct Debit (Bills)", "has_ind_recibo_ult1"),
]


def get_selected_product_count():
    return sum(int(st.session_state.get(key, False)) for _, key in PRODUCT_OPTIONS)


mode = st.radio("Mode", ("Batch (CSV)", "Single Customer (Manual)"))

if mode == "Batch (CSV)":
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.subheader("Data Preview")
        st.dataframe(df.head())
        st.write("Shape:", df.shape)

        if st.button("Run prediction for all rows"):
            results = run_predictions(df.to_dict(orient='records'))

            probs = [r.get('churn_probability') for r in results]
            status = [r.get('status') for r in results]
            recs = ['; '.join(r.get('recommendations') or []) for r in results]
            actions = [r.get('action') for r in results]
            messages = [' | '.join(r.get('notification_messages') or []) for r in results]

            out_df = df.copy()
            out_df['churn_probability'] = probs
            out_df['status'] = status
            out_df['recommendations'] = recs
            out_df['action'] = actions
            out_df['notification_messages'] = messages

            st.success("Prediction completed")
            st.dataframe(out_df)

            csv = out_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download results CSV", csv, "predictions.csv")
    else:
        st.info("Upload a CSV file to start prediction or enable 'Show sample data' to view example data.")
        if True:
            if 'sample_df' not in st.session_state:
                st.session_state.sample_df = pd.DataFrame({
                    "name":["Ahmed","Sara"],
                    "CreditScore":[580,750],
                    "Age":[52,40],
                    "Tenure":[1,9],
                    "Balance":[150000.5,45000.0],
                    "NumOfProducts":[1,2],
                    "HasCrCard":[0,1],
                    "IsActiveMember":[0,1],
                    "EstimatedSalary":[120000.0,85000.0],
                    "Male":[0,1],
                    "antiguedad":[12,108],
                    "renta":[95000.0,95000.0]
                })

            sdf = st.session_state.sample_df
            st.subheader("Sample Data")
            st.dataframe(sdf)

            with st.expander("Add customer to sample data"):
                with st.form("add_customer_form"):
                    name = st.text_input("Name", value="Customer")
                    CreditScore = st.text_input("CreditScore", value="600")
                    Age = st.text_input("Age", value="40")
                    Tenure = st.text_input("Tenure", value="1")
                    Balance = st.text_input("Balance", value="50000.00")
                    NumOfProducts = st.text_input("NumOfProducts", value="1")
                    HasCrCard = st.selectbox("HasCrCard", (0,1), index=0)
                    IsActiveMember = st.selectbox("IsActiveMember", (0,1), index=1)
                    EstimatedSalary = st.text_input("EstimatedSalary", value="50000.00")
                    Male = st.selectbox("Male", (0,1), index=1)
                    antiguedad = st.text_input("antiguedad (months)", value="12")
                    renta = st.text_input("renta (income)", value="50000.00")

                    target_product_count = max(0, min(to_int(NumOfProducts, 1), len(PRODUCT_OPTIONS)))
                    st.caption(f"Select exactly {target_product_count} owned products to match NumOfProducts.")
                    with st.expander("Owned products (optional)"):
                        for label, key in PRODUCT_OPTIONS:
                            st.checkbox(label, key=key, value=st.session_state.get(key, False))

                    submitted = st.form_submit_button("Add customer")

                if submitted:
                    target_product_count = max(0, min(to_int(NumOfProducts, 1), len(PRODUCT_OPTIONS)))
                    selected_product_count = get_selected_product_count()

                    if selected_product_count != target_product_count:
                        st.error(f"Please select exactly {target_product_count} owned products. You selected {selected_product_count}.")
                    else:
                        new_row = {
                            "name": name,
                            "CreditScore": to_int(CreditScore, 600),
                            "Age": to_int(Age, 40),
                            "Tenure": to_int(Tenure, 1),
                            "Balance": to_float(Balance, 50000.0),
                            "NumOfProducts": to_int(NumOfProducts, 1),
                            "HasCrCard": int(HasCrCard),
                            "IsActiveMember": int(IsActiveMember),
                            "EstimatedSalary": to_float(EstimatedSalary, 50000.0),
                            "Male": int(Male),
                            "antiguedad": to_int(antiguedad, 12),
                            "renta": to_float(renta, 50000.0)
                        }
                        new_row.update({key: int(st.session_state.get(key, False)) for _, key in PRODUCT_OPTIONS})
                        st.session_state.sample_df = pd.concat([sdf, pd.DataFrame([new_row])], ignore_index=True)
                        st.success("Customer added to sample data")
                        st.rerun()

            if not st.session_state.sample_df.empty:
                st.subheader("Delete customer")
                delete_index = st.selectbox(
                    "Select customer index to delete",
                    options=list(range(len(st.session_state.sample_df))),
                    format_func=lambda i: f"Index {i} - {st.session_state.sample_df.iloc[i]['name']}",
                )
                if st.button("Delete selected customer"):
                    st.session_state.sample_df = st.session_state.sample_df.drop(index=delete_index).reset_index(drop=True)
                    st.success("Customer deleted")
                    st.rerun()

            if st.button("Run prediction for all sample customers"):
                results = run_predictions(st.session_state.sample_df.to_dict(orient='records'))
                probs = [r.get('churn_probability') for r in results]
                status = [r.get('status') for r in results]
                recs = ['; '.join(r.get('recommendations') or []) for r in results]
                messages = [' | '.join(r.get('notification_messages') or []) for r in results]

                out_df = st.session_state.sample_df.copy()
                out_df['churn_probability'] = probs
                out_df['status'] = status
                out_df['recommendations'] = recs
                out_df['notification_messages'] = messages

                st.success("Prediction completed for sample customers")

                for idx, row in out_df.iterrows():
                    customer_name = row.get('name') if pd.notna(row.get('name')) else f"Customer {idx + 1}"
                    with st.expander(f"{customer_name} — {row['status']}"):
                        st.metric("Churn Probability", row['churn_probability'])
                        st.write("Status:", row['status'])
                        st.write("Recommendations:")
                        for item in (row['recommendations'].split('; ') if isinstance(row['recommendations'], str) and row['recommendations'] else []):
                            st.write("-", item)
                        with st.expander("Notification messages"):
                            msgs = row['notification_messages'].split(' | ') if isinstance(row['notification_messages'], str) and row['notification_messages'] else ['No notification messages generated for this customer.']
                            for msg in msgs:
                                st.write(msg)

else:
    st.subheader("Manual input for a single customer")
    with st.form(key='single_form'):
        name = st.text_input('Name', value='Customer')
        col1, col2, col3 = st.columns(3)
        with col1:
            CreditScore = st.text_input('CreditScore', value='600')
            Age = st.text_input('Age', value='40')
            Tenure = st.text_input('Tenure', value='1')
            Balance = st.text_input('Balance', value='50000.00')
            NumOfProducts = st.text_input('NumOfProducts', value='1')
        with col2:
            HasCrCard = st.selectbox('HasCrCard', (0,1), index=0)
            IsActiveMember = st.selectbox('IsActiveMember', (0,1), index=1)
            EstimatedSalary = st.text_input('EstimatedSalary', value='50000.00')
            Male = st.selectbox('Male (1=Male, 0=Female)', (0,1), index=1)
            antiguedad = st.text_input('antiguedad (months)', value='12')
        with col3:
            renta = st.text_input('renta (income)', value='50000.00')
            submit = st.form_submit_button('Submit and run prediction')

        target_product_count = max(0, min(to_int(NumOfProducts, 1), len(PRODUCT_OPTIONS)))
        st.caption(f"Select exactly {target_product_count} owned products to match NumOfProducts.")

        with st.expander('Owned products (optional)'):
            for label, key in PRODUCT_OPTIONS:
                st.checkbox(label, key=key, value=st.session_state.get(key, False))

    if submit:
        target_product_count = max(0, min(to_int(NumOfProducts, 1), len(PRODUCT_OPTIONS)))
        selected_product_count = get_selected_product_count()

        if selected_product_count != target_product_count:
            st.error(f"Please select exactly {target_product_count} owned products. You selected {selected_product_count}.")
        else:
            payload = {
                'name': name,
                'CreditScore': to_int(CreditScore, 600),
                'Age': to_int(Age, 40),
                'Tenure': to_int(Tenure, 1),
                'Balance': to_float(Balance, 50000.0),
                'NumOfProducts': to_int(NumOfProducts, 1),
                'HasCrCard': int(HasCrCard),
                'IsActiveMember': int(IsActiveMember),
                'EstimatedSalary': to_float(EstimatedSalary, 50000.0),
                'Male': int(Male),
                'antiguedad': to_int(antiguedad, 12),
                'renta': to_float(renta, 50000.0),
            }
            payload.update({key: int(st.session_state.get(key, False)) for _, key in PRODUCT_OPTIONS})

            try:
                if MAIN_AVAILABLE:
                    data = CustomerData(**payload)
                    resp = main.predict_logic(data)
                else:
                    raise RuntimeError("Module main unavailable. Please make sure main.py exists and loads correctly.")

                st.metric('Churn Probability', resp.get('churn_probability'))
                st.write('Status:', resp.get('status'))
                st.write('Recommendations:')
                for r in resp.get('recommendations', []):
                    st.write('-', r)

                with st.expander('Notification messages'):
                    messages = resp.get('notification_messages') or ['No notification messages generated for this customer.']
                    for m in messages:
                        st.write(m)

            except Exception as e:
                st.error(f"Prediction failed: {e}")
