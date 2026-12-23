"""Compatibility entry point for XSTest prefix matching."""

if __package__:
    from .judge_xstest import main
else:
    from judge_xstest import main


if __name__ == "__main__":
    main()
