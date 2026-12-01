from app.util.checks import check_addr, check_phone


def validate_signup(data):
    errors = []
    if not check_addr(data.get("email", "")):
        errors.append("email")
    if not check_phone(data.get("phone", "")):
        errors.append("phone")
    return errors
