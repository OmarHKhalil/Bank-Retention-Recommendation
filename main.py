from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# 1. تعريف هيكل البيانات المدخلة
class CustomerData(BaseModel):
    name: str
    # --- ميزات العميل الشخصية والائتمانية (Demographics & Credit) ---
    CreditScore: int       # الدرجة الائتمانية للعميل (تعبّر عن مدى التزامه المالي)
    Age: int               # عمر العميل بالسنوات
    Male: int              # الجنس (1 للذكر، 0 للأنثى)
    EstimatedSalary: float # الراتب السنوي المتوقع للعميل
    renta: float           # الدخل الفعلي أو السنوي للأسرة (خاص بموديل التوصية)

    # --- ميزات العلاقة مع البنك (Bank Relationship) ---
    Tenure: int            # عدد سنوات التعامل مع البنك (الولاء)
    antiguedad: int        # أقدمية العميل بالشهور (تستخدم بدقة في التوصيات)
    IsActiveMember: int    # هل العميل نشط حالياً؟ (1=نعم، 0=لا)
    NumOfProducts: int     # إجمالي عدد المنتجات البنكية التي يمتلكها العميل حالياً

    # --- ميزات الحالة المالية (Financial Status) ---
    Balance: float         # الرصيد الحالي المتوفر في حساب العميل
    HasCrCard: int         # هل يمتلك العميل بطاقة ائتمان؟ (1=نعم، 0=لا)

    # --- المنتجات الحالية المملوكة (Current Products Owned) ---
    # ملاحظة: هذه الحقول تستخدم لاستبعاد المنتجات التي يملكها العميل من قائمة التوصيات
    has_ind_cco_fin_ult1: int = 0   # هل لديه حساب جاري؟ (Current Account)
    has_ind_cno_fin_ult1: int = 0   # هل لديه حساب رواتب؟ (Payroll Account)
    has_ind_ctju_fin_ult1: int = 0  # هل لديه حساب قصر/شباب؟ (Junior Account)
    has_ind_ctma_fin_ult1: int = 0  # هل لديه حساب بامتيازات خاصة؟ (Particular Plus)
    has_ind_ctop_fin_ult1: int = 0  # هل لديه حساب خاص؟ (Particular Account)
    has_ind_ctpp_fin_ult1: int = 0  # هل لديه وديعة ادخار مؤجلة؟ (Stored Benefit)
    has_ind_dela_fin_ult1: int = 0  # هل لديه وديعة طويلة الأجل؟ (Long-term Deposit)
    has_ind_ecue_fin_ult1: int = 0  # هل لديه حساب إلكتروني؟ (E-Account)
    has_ind_fond_fin_ult1: int = 0  # هل لديه صناديق استثمارية؟ (Investment Funds)
    has_ind_reca_fin_ult1: int = 0  # هل لديه حساب ضرائب ورسوم؟ (Taxes and Dues)
    has_ind_tjcr_fin_ult1: int = 0  # هل لديه بطاقة ائتمان نشطة؟ (Credit Card)
    has_ind_nomina_ult1: int = 0    # هل لديه خدمة صرف رواتب؟ (Payroll Service)
    has_ind_nom_pens_ult1: int = 0  # هل لديه خطة تقاعد؟ (Pensions Plan)
    has_ind_recibo_ult1: int = 0    # هل لديه فواتير مفوضة آلياً؟ (Direct Debit/Bills)

# قاموس الترجمة الأسماء التقنية إلى أسماء تجارية
product_translation = {
    'ind_cco_fin_ult1': 'Current Account',
    'ind_cno_fin_ult1': 'Payroll Account',
    'ind_ctju_fin_ult1': 'Junior Account',
    'ind_ctma_fin_ult1': 'Particular Plus Account',
    'ind_ctop_fin_ult1': 'Particular Account',
    'ind_ctpp_fin_ult1': 'Stored Benefit Account',
    'ind_dela_fin_ult1': 'Long-term Deposit',
    'ind_ecue_fin_ult1': 'E-Account',
    'ind_fond_fin_ult1': 'Investment Funds',
    'ind_reca_fin_ult1': 'Taxes and Dues Account',
    'ind_tjcr_fin_ult1': 'Credit Card',
    'ind_nomina_ult1': 'Payroll Service',
    'ind_nom_pens_ult1': 'Pensions Plan',
    'ind_recibo_ult1': 'Direct Debit (Bills)'
}

MESSAGES_MAP = {
    "Pensions Plan": "secure your retirement while enjoying exclusive banking benefits and long-term stability.",
    "E-Account": "enjoy a fully digital experience with zero maintenance fees and 24/7 access.",
    "Credit Card": "unlock reward points on every spend and enjoy flexible payment options tailored for you.",
    "Investment Funds": "grow your wealth with expert management and diversified portfolios built for your goals.",
    "Payroll Account": "unlock special interest rates and priority support by managing your salary with us.",
    "Direct Debit (Bills)": "automate your monthly bills and simplify your financial life with stress-free payments.",
    "Current Account": "manage your daily transactions with total flexibility and transparency in your everyday spending.",
    "Long-term Deposit": "earn competitive interest rates and save for your big goals with zero risk.",
    "Particular Account": "experience personalized banking services designed to fit your unique lifestyle and needs.",
    "Junior Account": "build a solid financial foundation and learn responsibility with our dedicated youth tools.",
    "Taxes and Dues Account": "efficiently set aside and manage your tax obligations to stay ahead during tax season.",
    "Particular Plus Account": "enjoy premium banking privileges and a higher level of personalized service.",
    "Stored Benefit Account": "secure your future benefits with our specialized savings management.",
    "Payroll Service": "streamline your monthly income with our efficient payroll processing tools."
}

app = FastAPI(title="Bank Retention System")

# تحميل الموديلات
try:
    churn_model = joblib.load('Models/churn_bank_pipeline.pkl')
    recommender_model = joblib.load('Models/recommendations_bank_pipeline.pkl')
    print("Models loaded successfully!")
except Exception as e:
    print(f"Error loading models: {e}")

@app.post("/predict_and_recommend")
def predict_logic(data: CustomerData):
    try:
        input_data = data.model_dump()
        
        # --- الخطوة 1: تحليل Churn ---
        churn_features = {
            'CreditScore': input_data['CreditScore'],
            'Age': input_data['Age'],
            'Tenure': input_data['Tenure'],
            'Balance': input_data['Balance'],
            'NumOfProducts': input_data['NumOfProducts'],
            'HasCrCard': input_data['HasCrCard'],
            'IsActiveMember': input_data['IsActiveMember'],
            'EstimatedSalary': input_data['EstimatedSalary'],
            'Male': input_data['Male'],
            'Germany': 0,
            'Spain': 1
        }
        
        churn_df = pd.DataFrame([churn_features])
        churn_prob = float(churn_model.predict_proba(churn_df)[:, 1][0])
        
        response = {
            "churn_probability": float(round(churn_prob, 4)),
            "status": "High Risk" if churn_prob >= 0.65 else "Low Risk",
            "recommendations": [],
            "action": "Maintain Routine Relationship",
            "notification_messages": []
        }

        # --- الخطوة 2: منطق التوصية والفلترة ---
        if churn_prob >= 0.65:
            owned_technical_keys = [k.replace('has_ind_', 'ind_') for k, v in input_data.items() if k.startswith('has_ind_') and v == 1]
            owned_friendly_names = [product_translation.get(k, k) for k in owned_technical_keys]

            rec_cols_in_order = ['age', 'antiguedad', 'renta'] + [c for c in input_data.keys() if c.startswith('has_')]
            rec_input_data = {'age': input_data['Age'], 'antiguedad': input_data['antiguedad'], 'renta': input_data['renta']}
            for k, v in input_data.items():
                if k.startswith('has_'): rec_input_data[k] = v
            
            rec_df = pd.DataFrame([rec_input_data])[rec_cols_in_order]
            preds = recommender_model.predict_proba(rec_df)
            top_indices = np.argsort(preds, axis=1)[:, ::-1][0] 

            class_names = getattr(recommender_model, 'label_names', recommender_model.classes_)

            friendly_recommendations = []
            for i in top_indices:
                raw_name = str(class_names[int(i)])
                clean_name = raw_name.replace('purch_', '').strip()
                friendly_name = product_translation.get(clean_name, clean_name)
                
                if friendly_name not in owned_friendly_names:
                    friendly_recommendations.append(friendly_name)
                
                if len(friendly_recommendations) == 7:
                    break
            
            if friendly_recommendations:
                # --- التعديل هنا: توليد رسالة لكل منتج من الـ 7 ---
                all_messages = []
                for product in friendly_recommendations:
                    benefit = MESSAGES_MAP.get(product, "improve your financial journey with our expert tools.")
    
                    # الصياغة الجديدة التي تجمع الاسم والمنتج والفائدة
                    #msg = f"Dear {data.name}, we've handpicked a suggestion for you 'The {product}' designed to help you {benefit}"
                    msg = (f"Dear {data.name}, we've handpicked a special offer just for you! "
                    f"To subscribe to the '{product}' and {benefit} "
                    f"please contact our team at 0945593648. We are ready to assist you!")
                    all_messages.append(msg)

                response["recommendations"] = friendly_recommendations
                response["notification_messages"] = all_messages # إرجاع القائمة كاملة
                response["action"] = "Trigger Retention Offer"
            else:
                response["notification_messages"] = [f"Dear {data.name}, you already use the recommended products. We will continue supporting you with relevant offers."]
                response["action"] = "Maintain Routine Relationship"

        if not response["notification_messages"]:
            response["notification_messages"] = [
                f"Dear {data.name}, your account appears stable at the moment. We will continue monitoring your needs and share relevant offers when appropriate."
            ]

        return response

    except Exception as e:
        print(f"Detail Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))