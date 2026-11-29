def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Train a deterministic byte-pair encoding vocabulary.

    Returns:
        {
            "vocab": [[token_id, byte_values], ...],
            "merges": [[left_id, right_id, new_id], ...]
        }
    """

    # 1. 将语料转换为 UTF-8 字节序列
    sequences = [
        list(text.encode("utf-8"))
        for text in corpus
    ]

    # 初始 token ID 为 0~255
    token_bytes = {
        i: bytes([i])
        for i in range(256)
    }

    vocab = []
    merges = []

    next_id = 256

    # 2. 不需要新增 token 时直接返回
    while next_id < vocab_size:

        # 3. 统计所有字符串中的相邻 token 对
        pair_counts = {}

        for sequence in sequences:
            for i in range(len(sequence) - 1):
                pair = (sequence[i], sequence[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

        # 没有可合并的 token 对
        if not pair_counts:
            break

        # 4. 选择出现次数最多的 token 对
        # 频率相同时：
        # 优先选择左 token 字节串字典序较大的 pair
        # 左 token 相同时，再比较右 token
        best_pair = None
        best_key = None

        for pair, count in pair_counts.items():
            left_id, right_id = pair

            key = (
                count,
                token_bytes[left_id],
                token_bytes[right_id]
            )

            if best_key is None or key > best_key:
                best_key = key
                best_pair = pair

        left_id, right_id = best_pair

        # 5. 创建新 token
        new_id = next_id
        new_bytes = (
            token_bytes[left_id] +
            token_bytes[right_id]
        )

        token_bytes[new_id] = new_bytes

        vocab.append([
            new_id,
            list(new_bytes)
        ])

        merges.append([
            left_id,
            right_id,
            new_id
        ])

        # 6. 在每个字符串内部执行合并
        # 从左到右替换，不允许重叠
        for sequence in sequences:
            merged_sequence = []
            i = 0

            while i < len(sequence):
                if (
                    i < len(sequence) - 1
                    and sequence[i] == left_id
                    and sequence[i + 1] == right_id
                ):
                    merged_sequence.append(new_id)
                    i += 2
                else:
                    merged_sequence.append(sequence[i])
                    i += 1

            sequence[:] = merged_sequence

        # 7. 下一个 token ID
        next_id += 1

    return {
        "vocab": vocab,
        "merges": merges
    }