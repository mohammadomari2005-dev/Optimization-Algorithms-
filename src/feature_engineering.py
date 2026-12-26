def add_ratios(df):
    """Two traffic ratios: bytes and packets, sent relative to received."""
    return df.assign(
        byte_ratio=df["sbytes"] / (df["dbytes"] + 1),   # +1 avoids dividing by zero
        pkt_ratio=df["spkts"] / (df["dpkts"] + 1),
    )
    
    