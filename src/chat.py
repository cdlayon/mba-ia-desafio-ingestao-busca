from search import search_prompt

EXIT_COMMANDS = {"sair", "exit", "quit"}


def main():

    print("Faça sua pergunta:\n(digite 'sair' para encerrar)\n")
    while True:
        try:
            question = input("PERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in EXIT_COMMANDS:
            break

        try:
            answer = search_prompt(question)
        except Exception as exc:
            print(f"Erro ao processar a pergunta: {exc}\n")
            continue

        print(f"RESPOSTA: {answer}\n---\n")


if __name__ == "__main__":
    main()
