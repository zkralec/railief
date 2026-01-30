import re

def categorize_email(text: str) -> str:
    text = text.lower()

    if re.search(r"refund|return|broken|damaged|defective", text):
        return "REFUND"
    elif re.search(r"where.*order|tracking|shipped|delivery|eta", text):
        return "ORDER_STATUS"
    elif re.search(r"size|spec|compatible|warranty|product", text):
        return "GENERAL_QUESTION"
    elif re.search(r"invoice|payment|charged|billing", text):
        return "PAYMENT"
    else:
        return "GENERAL"
