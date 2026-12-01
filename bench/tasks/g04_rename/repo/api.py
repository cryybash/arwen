from users import get_usr


def handler(user_id):
    name = get_usr(user_id)
    if name is None:
        return {"status": 404}
    return {"status": 200, "name": name}
