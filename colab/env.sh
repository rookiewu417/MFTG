# sourced by the other colab/*.sh scripts
SES=${SES:-e2eA}                                  # Colab session name
LINE=${LINE:-mftg}                                # which line the results belong to: mftg | repro  -> runs/$LINE/
MFTG_ROOT=${MFTG_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}   # repo root (local WSL)
export COLAB_PY=${COLAB_PY:-$HOME/.local/share/uv/tools/google-colab-cli/bin/python3}   # python of the colab CLI (keeper_exec.py, drive_sync.py)
export COLAB_ACCOUNTS=${COLAB_ACCOUNTS:-$HOME/.colab-accounts}   # HOME of each secondary account (colab/login.sh)
export COLAB_BIN=${COLAB_BIN:-$HOME/.local/bin/colab}   # fixed before keeper.sh switches HOME to an account dir
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH=$HOME/.local/bin:$PATH;; esac   # colab CLI
[ -f $MFTG_ROOT/colab/env.local.sh ] && . $MFTG_ROOT/colab/env.local.sh   # host-only settings, not in git
SCRATCH=${MFTG_SCRATCH:-/tmp/mftg_colab}; mkdir -p "$SCRATCH"   # small temp files (status, job json, markers)
K=$MFTG_ROOT/build/keeper
# Google account of the session: main = the default login; others live under ~/.colab-accounts/<name> (colab/login.sh).
# Recorded per session in build/keeper/account_<SES> by colab/start.sh, so every script picks the right account.
ACCT=${ACCT:-$(cat $K/account_$SES 2>/dev/null)}; ACCT=${ACCT:-main}
if [ "$ACCT" != main ]; then export COLAB_ACCT=$ACCT; case ":$PATH:" in *":$MFTG_ROOT/colab/acct:"*) ;; *) export PATH=$MFTG_ROOT/colab/acct:$PATH;; esac; fi
