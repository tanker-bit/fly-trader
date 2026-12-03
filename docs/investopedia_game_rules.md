# Investopedia Trading Game: rules sheet (V1)

Source: the game's Details page, pasted by the user on 2026-11-24. Public default game, start March 29, 2021, no end date,
3,153,320 players, $100,000 starting cash. Not verified against Investopedia's terms of service (still open).

| Rule | Game setting | What the fly does |
|---|---|---|
| Commission (stock, option, per contract) | Disabled | 0 commission in the sim |
| Market delay | 20 minutes | Orders are placed from the previous close's list; fills come at a delayed quote, so no same-day edge from intraday data |
| Daily volume limit | Disabled | The game never blocks by volume. Our 5% of daily dollar volume cap (U5) is OUR own safety rule, not a game rule |
| Minimum price / minimum price short | Disabled | Penny stocks are allowed. Our liquidity filter keeps us out of them |
| Diversification limit | Disabled | No game cap per position. Our own limits apply (ETF core >= 30%) |
| Quick sell | Disabled | None |
| Margin trading | Yes (interest 0.08%) | NOT used: long-only, cash only |
| Short selling | Yes | NOT used |
| Option trading | Yes | NOT used |
| Cash interest | Disabled | Idle cash earns 0, so cash has a real cost against holding the ETF core |
| Portfolio resetting | Yes | Possible, but it wipes the live portfolio. Never from code |
| Portfolio viewing | Yes (public) | Other players can see the portfolio |
| Late entry | Yes | Not relevant |

Consequences for the sim:
- U5's spread and impact costs are a realism cushion. The game itself charges nothing, so sim results with U5 are pessimistic versus the game.
- Whole shares, long only, US exchanges (earlier third-party sources; confirm with the probe).
- This is a public default game: one portfolio per account. A private game for testing needs its own game and the library cannot pick games (open question).
