import sys
from gui import GUIMain
from extra.CLIMain import CLIMain

USAGE_TEMPLATE = """
For help on arguments =                      main.py --usage
For running tests on a photo without GUI =   main.py -f <path to image>
For running application in GUI mode =        main.py
"""


def main() -> None:
    args = sys.argv[1:]

    if not args:
        GUIMain.App().Start()
    elif args[0] == "--usage":
        print(USAGE_TEMPLATE)
    elif args[0] == "-f":
        if len(args) < 2:
            print("Error: -f requires a path to an image")
            sys.exit(1)
        CLIMain.RunTests(args[1])
    else:
        print(f"Error: unknown argument '{args[0]}'. For arguments guide, use --usage.")
        sys.exit(1)


if __name__ == "__main__":
    main()
