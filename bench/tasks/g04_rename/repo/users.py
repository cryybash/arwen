_USERS = {1: "ada", 2: "grace", 3: "linus"}


def get_usr(user_id):
    """Return the username for an id, or None."""
    return _USERS.get(user_id)


def all_users():
    return [get_usr(i) for i in sorted(_USERS)]
