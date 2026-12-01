import argparse

from formatter import format_json, format_table
from inventory import load_items


def main(argv=None):
    parser = argparse.ArgumentParser(description="Show inventory")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)
    items = load_items()
    print(format_json(items) if args.json else format_table(items))


if __name__ == "__main__":
    main()
