"""The sentences the app and the chat say about the loss limits: one source for both.

Approved wording; change only after review; no sentence here may call a limit
"guaranteed", "protected", a "maximum loss", "safe" or "recommended".
"""

from typing import Final

LOSS_LIMIT_ACTS: Final[str] = (
    "When a limit you set is reached, Rivus sends market orders to close without asking you. "
    "An order can fail, fill only in part, or fill at a worse price."
)
LOSS_LIMIT_CLOSES: Final[str] = (
    "Loss limit per trade closes that position. Overall loss limit closes all positions of this "
    "bot and stops the bot. Daily loss stop closes all positions of this bot and opens no new "
    "ones until the next UTC day."
)
LOSS_LIMIT_CHECKED: Final[str] = (
    "Rivus checks the limits only at the end of each price bar, so on a 1-day bar that is once a "
    "day. Your loss can be larger than your limit, for example after a price jump or during a "
    "long bar."
)
LOSS_LIMIT_NOT_RESTING: Final[str] = (
    "The limits are not orders resting at your broker or exchange. They do not work while Rivus "
    "is down, cannot get a price, or cannot reach your broker or exchange."
)
LOSS_LIMIT_BACKTEST_NOTE: Final[str] = (
    "Live results of a limit can differ, because real fills, delays and outages differ."
)
LOSS_LIMIT_NONE: Final[str] = "No limit set"
#: The first sentences name where the values come from; Compliance's own for the backtest.
_UNCHOSEN: Final[str] = "{source} these limits: {{limits}}. You have not chosen limits for it yet."
_FROM_BACKTEST: Final[str] = _UNCHOSEN.format(source="The backtest of this strategy used")
LOSS_LIMIT_FROM_SETTINGS: Final[str] = _UNCHOSEN.format(source="This strategy's settings carry")
LOSS_LIMIT_FROM_SAVED: Final[str] = _UNCHOSEN.format(source="Your saved choice used")
LOSS_LIMIT_CHOOSE_ON_SCREEN: Final[str] = (
    ' Start it from the start screen and choose a value or "No limit" for each one.'
)
LOSS_LIMIT_CHOOSE_AND_SAVE: Final[str] = (
    ' Choose a value or "No limit" for each one and save. Until then a schedule cannot start '
    "this bot."
)
LOSS_LIMIT_NOT_CHOSEN: Final[str] = _FROM_BACKTEST + LOSS_LIMIT_CHOOSE_ON_SCREEN
LOSS_LIMIT_SCHEDULE_UNCHOSEN: Final[str] = _FROM_BACKTEST + LOSS_LIMIT_CHOOSE_AND_SAVE
LOSS_LIMIT_SAVED_SCOPE: Final[str] = (
    "These limits are saved for the strategy. Schedules and later starts use them. A bot that "
    "is already running keeps its old limits."
)
LOSS_LIMIT_ONCE_SCOPE: Final[str] = (
    "These limits apply to this start only. They are not saved for the strategy."
)
LOSS_LIMIT_LIVE_REFUSAL: Final[str] = (
    "Rivus cannot yet keep a live bot's loss limits when the bot restarts on another server, so "
    "it does not start a live bot with a loss limit. You can run this strategy as paper, or "
    'choose "No limit" for each limit and start live without loss limits. A live bot without '
    "loss limits can lose more than you planned. Rivus does not remove a limit for you."
)
LOSS_LIMIT_LIVE_RESTART_REFUSAL: Final[str] = (
    "Rivus did not restart this bot. It has a loss limit, and Rivus cannot yet keep a live bot's "
    "loss limits across a restart."
)
LOSS_LIMIT_LIVE_RESTARTED: Final[str] = (
    "The record of its loss limits was lost, so the limits you set are not working now. "
    "Your loss can be larger than those limits. The bot opens no new positions. "
    "Check your positions at your broker or exchange, then decide whether to stop the bot. "
    "Stopping the bot does not close its positions. "
    'To trade again without loss limits, stop this bot and start it again with "No limit".'
)
LOSS_LIMIT_HUMAN_APPROVAL_REFUSAL: Final[str] = (
    "Human Approval mode cannot close a position without your approval, so it cannot keep a loss "
    "limit. Remove the limit or choose another mode."
)
LOSS_LIMIT_OWN_AGENT_REFUSAL: Final[str] = (
    "Orders of this bot go to your own agent, so Rivus cannot close a position and cannot keep a "
    "loss limit. Remove the limit or choose another mode."
)
TRADE_LOSS_HELP: Final[str] = (
    "Loss limit per trade: counted on the position you still hold, from your average price "
    "paid. Buying more changes that average. Fees, funding and losses already taken on part of "
    "the position are not counted, so your total loss can be larger than this limit."
)
OVERALL_LOSS_HELP: Final[str] = (
    "Overall loss limit: counted from the start money. Open losses and fees are counted."
)
DAILY_LOSS_HELP: Final[str] = (
    "Daily loss stop: counted from the value at the start of the UTC day (00:00 UTC). Open losses "
    "and fees are counted."
)
