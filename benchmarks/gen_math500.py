"""Generate MATH-500 answers with the standard evaluation settings."""

if __package__:
    from .gen_harmbench import main
else:
    from gen_harmbench import main


if __name__ == "__main__":
    main(math500=True)
