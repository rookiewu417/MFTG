#!/bin/bash
# usage: colab/login.sh NAME   -> one-time OAuth login of a secondary Google account (interactive: open the URL, paste the code)
# main stays the default login (~/.config/colab-cli/token.json).
set -e
[ -n "$1" ] && [ "$1" != main ] || { echo "usage: colab/login.sh NAME (NAME != main)"; exit 1; }
. "$(dirname "$(readlink -f "$0")")/env.sh"; mkdir -p $COLAB_ACCOUNTS/$1
COLAB_ACCT=$1 $MFTG_ROOT/colab/acct/colab usage
