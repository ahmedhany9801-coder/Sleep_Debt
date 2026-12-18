"""Helpers that turn raw questionnaire answers into the features the models expect."""
from datetime import time

import numpy as np
import pandas as pd

# نفس الأعمدة ونفس الترتيب اللي الموديلين اتدربوا بيهم (Model A)
FEATURES = [
    "SLD012", "SLD013",
    "Bedtime_Shift_Hours", "Waketime_Shift_Hours",
    "RIDAGEYR", "RIAGENDR", "DMDEDUC2_Clean", "INDFMPIR",
]

# اختيارات الواجهة -> الأكواد اللي الموديل اتدرب عليها
GENDER_OPTIONS = {"ذكر": 1, "أنثى": 2}

EDUCATION_OPTIONS = {   # ترجمة مصرية تقريبية لفئات NHANES
    "أقل من الإعدادية": 1,
    "إعدادية / ثانوية غير مكتملة": 2,
    "ثانوية عامة أو دبلوم": 3,
    "جامعة / معهد غير مكتمل": 4,
    "بكالوريوس أو أعلى": 5,
}

# خط الفقر الأمريكي (HHS 2023، الولايات الـ48 + DC)
POVERTY_BASE = 14_580
POVERTY_PER_EXTRA_PERSON = 5_140
PIR_CAP = 5.0   # NHANES بيحط 5 لأي نسبة أعلى


def time_to_hours(t: time) -> float:
    """وقت (ساعة:دقيقة) -> ساعات عشرية. مثال: 23:30 -> 23.5"""
    return t.hour + t.minute / 60


def sleep_hours(bedtime: time, waketime: time) -> float:
    """ساعات النوم من وقت النوم للصحيان (بيعدّي منتصف الليل)، مقرّبة لأقرب نص ساعة (النصف بيتقرّب لأعلى)."""
    duration = (time_to_hours(waketime) - time_to_hours(bedtime)) % 24
    return np.floor(duration * 2 + 0.5) / 2   # التقريب لأعلى عند المنتصف (7.25 -> 7.5) زي NHANES


def circular_shift(workday: time, free_day: time) -> float:
    """فرق الميعاد (إجازة - عمل) بالساعات، من -12 لـ +12.
    موجب = أتأخر في الإجازة، سالب = أبكر.
    الفرق 12 ساعة بالظبط غامض الاتجاه، فبيرجع NaN زي ما حصل في التدريب."""
    diff = (time_to_hours(free_day) - time_to_hours(workday) + 12) % 24 - 12
    return np.nan if abs(diff) == 12 else diff


def poverty_ratio(annual_income_usd, household_size):
    """نسبة دخل الأسرة لخط الفقر الأمريكي. لو أي مدخل ناقص -> NaN (الموديل بيتعامل معاه)."""
    if annual_income_usd is None or household_size is None:
        return np.nan
    if annual_income_usd < 0 or household_size < 1:
        return np.nan
    guideline = POVERTY_BASE + POVERTY_PER_EXTRA_PERSON * (int(household_size) - 1)
    return min(annual_income_usd / guideline, PIR_CAP)


def build_features(workday_bed: time, workday_wake: time,
                   free_bed: time, free_wake: time,
                   age: int, gender_code: int, education_code: int,
                   annual_income_usd=None, household_size=None) -> pd.DataFrame:
    """يبني صف واحد بنفس أعمدة وترتيب الموديل."""
    row = {
        "SLD012": sleep_hours(workday_bed, workday_wake),
        "SLD013": sleep_hours(free_bed, free_wake),
        "Bedtime_Shift_Hours": circular_shift(workday_bed, free_bed),
        "Waketime_Shift_Hours": circular_shift(workday_wake, free_wake),
        "RIDAGEYR": float(age),
        "RIAGENDR": float(gender_code),
        "DMDEDUC2_Clean": float(education_code),
        "INDFMPIR": poverty_ratio(annual_income_usd, household_size),
    }
    return pd.DataFrame([row], columns=FEATURES)
