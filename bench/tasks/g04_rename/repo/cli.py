import sys

import users


def main(argv):
    uid = int(argv[1])
    print(users.get_usr(uid) or "unknown")


if __name__ == "__main__":
    main(sys.argv)
