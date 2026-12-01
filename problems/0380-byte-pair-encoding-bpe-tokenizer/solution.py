def byte_pair_encoding(corpus: dict, num_merges: int) -> list:
    merges = []

    for _ in range(num_merges):

        # STEP 1: Count all adjacent pairs
        pair_counts = {}

        for word, frequency in corpus.items():

            tokens = word.split()

            for i in range(len(tokens) - 1):

                pair = (tokens[i], tokens[i + 1])

                pair_counts[pair] = pair_counts.get(pair, 0) + frequency

        # STEP 2: Stop if no pairs exist
        if not pair_counts:
            break

        # Find the most frequent pair
        best_pair = max(pair_counts, key=pair_counts.get)

        # STEP 3: Record the merge
        merges.append(best_pair)

        # STEP 4: Merge the pair throughout the corpus
        new_corpus = {}

        for word, frequency in corpus.items():

            tokens = word.split()
            new_tokens = []

            i = 0

            while i < len(tokens):

                if (i < len(tokens) - 1 and
                    (tokens[i], tokens[i + 1]) == best_pair):

                    new_tokens.append(tokens[i] + tokens[i + 1])
                    i += 2

                else:
                    new_tokens.append(tokens[i])
                    i += 1

            new_word = " ".join(new_tokens)
            new_corpus[new_word] = frequency

        corpus = new_corpus

    return merges
