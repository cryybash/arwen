def send_email(to, subject, body):
    """Pretend to send an email. Does not validate the address."""
    return {"to": to, "subject": subject, "len": len(body)}
