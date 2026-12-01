def most_frequent_pair(sequences):
    counts = {}
    for seq in sequences:
        for i in range (len(seq)-1 ):
            pair = (seq[i],seq[i+1])
            counts[pair] = counts.get(pair, 0) + 1 

    if counts == {}:
        return None
    return max(counts, key=counts.get)
    