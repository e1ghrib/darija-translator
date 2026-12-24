#!/usr/bin/env bash
# The git repository of the project. Rules: nothing is overwritten or deleted, no force-push, no reset of files;
# every commit, push, merge and branch change is confirmed; tokens, protected corpora and models are never committed.

MAX_MB=50                        # GitHub warns above 50 MB and refuses above 100 MB
SECRETS='hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}'

need_git() {
  command -v git >/dev/null || { fail "git is not installed."; return; }
  [ "$(git rev-parse --show-toplevel 2>/dev/null)" = "$(pwd -P)" ] && return 0
  echo "This folder is not a git repository (project installed from a zip?). To get one:"
  echo "  git clone $REPO_URL"
  return 1
}

branch_name() { git branch --show-current; }
has_changes() { [ -n "$(git status --porcelain)" ]; }
remote_url() { git remote get-url origin 2>/dev/null | sed 's#://[^/@]*@#://#'; }       # without a password, if any
on_github() { git rev-parse -q --verify "refs/remotes/origin/$1" >/dev/null; }
git_plain() { git --no-pager "$@"; }                       # printed in the menu, not in "less"
git_paths() { GIT_LITERAL_PATHSPECS=1 git "$@"; }          # a file name with * or [ is only a name

fetch_github() {
  git remote get-url origin >/dev/null 2>&1 || { fail "this repository has no 'origin' remote."; return; }
  update_remote .
  echo "Contacting $(remote_url) ..."
  git fetch -q origin '+refs/heads/*:refs/remotes/origin/*' || fail "GitHub could not be reached, or access was refused."
}

need_branch() {
  [ -n "$(branch_name)" ] && return 0
  echo "No branch is checked out (detached HEAD). Create or choose a branch first."
  return 1
}

need_identity() {                # git refuses to commit without a name
  local name email
  git var GIT_AUTHOR_IDENT >/dev/null 2>&1 && [ -n "$(git config user.email)" ] && return 0
  echo "Git does not know your name yet. It is written in the commits, and public if the repository is."
  ask "Name"; name="$ANSWER"
  ask "Email (GitHub offers a private one on https://github.com/settings/emails)"; email="$ANSWER"
  [ -n "$name" ] && [ -n "$email" ] || { echo "Cancelled."; return 1; }
  git config user.name "$name" && git config user.email "$email"
}

git_status() {
  git_plain status -sb
  has_changes || echo "Nothing to commit."
  local n; n="$(git stash list | wc -l)"
  [ "$n" -eq 0 ] || echo "Changes put aside (stash): $n"
}

git_changes() {
  has_changes || { echo "No local modification."; return; }
  git_plain status --short
  echo; git_plain diff --stat HEAD
  if confirm "Show the modified lines?"; then
    if [ -t 1 ]; then git diff HEAD; else git_plain diff HEAD; fi
  fi
}

# A branch with everything: commits, modified files and new files (not the ignored ones). The working folder, the
# index and the current branch are not touched: the snapshot is made with a temporary index.
make_backup() {
  local name tmp tree commit
  name="backup/$(branch_name | tr '/' '-' | grep . || echo detached)-$(date +%Y%m%d-%H%M%S)"
  tmp="$(mktemp -d)" || return
  cp "$(git rev-parse --git-path index)" "$tmp/index" 2>/dev/null
  if tree="$(GIT_INDEX_FILE="$tmp/index" git add -A && GIT_INDEX_FILE="$tmp/index" git write-tree)"; then
    if [ "$tree" = "$(git rev-parse 'HEAD^{tree}')" ]; then commit="$(git rev-parse HEAD)"
    else commit="$(git -c user.name=menu -c user.email=menu@localhost commit-tree "$tree" -p HEAD -m "Backup of the working folder")"; fi
  fi
  rm -rf "$tmp"
  if [ -z "${commit:-}" ] || ! git branch "$name" "$commit"; then fail "the backup could not be made"; return; fi
  echo "Backup made in the local branch $name (outputs/ and other ignored files are not in it)."
}

git_backup() {
  echo "This saves the commits, the modified files and the new files in a local branch. Nothing changes in the folder."
  confirm "Create the backup?" y || return
  make_backup
}

stash_changes() {                # everything that is not ignored; outputs/ is ignored, so it stays in place
  git -c user.name=menu -c user.email=menu@localhost stash push -q -u -m "menu $(date '+%Y-%m-%d %H:%M')" || { fail "the changes could not be put aside"; return; }
  echo "Your changes are put aside. To take them back: 'Take back changes put aside' in this menu."
}

restart_menu() {
  [ -f "$ROOT/menu.sh" ] || { echo "This branch has no menu.sh: the menu closes. Go back with: git switch -"; exit 0; }
  echo "The menu restarts with the code that is now in the folder."
  pause
  if [ -n "${HF_TOKEN:-}" ]; then export HF_TOKEN; fi
  exec bash "$ROOT/menu.sh"
}

git_pull() {                     # leaves UPDATED=1 if the code changed
  UPDATED=0
  need_idle && need_branch && fetch_github || return
  local branch ahead behind mine
  branch="$(branch_name)"
  on_github "$branch" || { echo "The branch $branch does not exist on GitHub: nothing to pull."; return; }
  read -r ahead behind < <(git rev-list --left-right --count "HEAD...origin/$branch")
  if [ "$behind" = 0 ]; then echo "Already up to date ($branch)."; return; fi
  echo; echo "$behind new commit(s) on GitHub for $branch:"
  git_plain log --oneline -n 20 "HEAD..origin/$branch"
  echo; git_plain diff --stat "HEAD...origin/$branch"
  [ "$ahead" = 0 ] || echo "You also have $ahead commit(s) that are not on GitHub: both are kept, joined by a merge commit."
  echo "outputs/ (models, scores) is not touched."
  confirm "Install these changes?" y || { echo "Cancelled."; return; }
  if confirm "Make a backup branch first?" y; then make_backup || return; fi

  # Files modified here and on GitHub: put aside, never overwritten. Other local changes simply stay in place.
  mine="$(comm -12 <({ git diff --name-only HEAD; git ls-files --others --exclude-standard; } | sort -u) \
                   <(git diff --name-only "HEAD...origin/$branch" | sort -u))"
  if [ -n "$mine" ]; then
    echo; echo "Modified both here and on GitHub:"; printf '%s\n' "$mine" | sed 's/^/  /'
    confirm "Put your local changes aside (git stash) to continue?" || { echo "Cancelled: nothing was changed."; return; }
    stash_changes || return
  fi
  if [ "$ahead" = 0 ]; then
    git merge -q --ff-only "origin/$branch" || { fail "the update was refused by git, nothing was changed."; return; }
  else
    need_identity || return
    if ! git merge -q --no-edit "origin/$branch"; then
      git merge --abort 2>/dev/null
      fail "the two versions change the same lines, or git refused the merge. The folder is back to its state before the merge."
      return
    fi
  fi
  UPDATED=1
  echo "Updated: $(git log -1 --format='%h %s')"
}

# ---------------------------------------------------------------------------- what must never be on GitHub
why_blocked() {                  # why_blocked REVISION PATH (empty revision: the index). Prints a reason, or nothing
  local rev="$1" path="$2" size
  case "${path,,}" in
    outputs/*|outputs-*/*|hf_cache/*) echo "training output"; return ;;
    *.safetensors|*.ckpt|*.pt|*.pth|*.bin|*.gguf|*.onnx) echo "model file"; return ;;
    .env|*/.env|*.env|.menu.conf|*.pem|*.key) echo "local configuration or key"; return ;;
    *madar*.tsv|*madar*.csv|*padic*.xml|*flores*.parquet|*terjam*.parquet|*terjman*.parquet) echo "dataset with a restricted licence"; return ;;
    data/corpora/*) ;;                             # redistributable, see data/corpora/README.md
    *.parquet|*.jsonl|*.arrow|*.tsv) echo "dataset outside data/corpora/ (licence not checked)"; return ;;
  esac
  size="$(git cat-file -s "$rev:$path" 2>/dev/null || echo 0)"
  if ((size > MAX_MB * 1048576)); then echo "larger than $MAX_MB MB"; return; fi
  # not "grep -q": it would stop early and make the pipe fail
  if git cat-file blob "$rev:$path" 2>/dev/null | grep -aE "$SECRETS" >/dev/null; then echo "contains an access token"; fi
}

git_commit() {
  need_branch || return
  has_changes || { echo "Nothing to commit."; return; }
  local files=() picked=() i index saved f why n branch
  mapfile -d '' -t files < <({ git diff --name-only --no-renames -z HEAD; git ls-files --others --exclude-standard -z; } | sort -zu)
  [ "${#files[@]}" -gt 0 ] || { echo "Nothing to commit."; return; }
  echo "Modified, new or deleted files:"
  for i in "${!files[@]}"; do printf '%3d. %s\n' $((i + 1)) "${files[$i]}"; done
  ask "Files to commit: numbers separated by spaces, or all (0: cancel)" "all"
  if [ "${ANSWER,,}" = all ]; then picked=("${files[@]}")
  else
    for n in ${ANSWER//,/ }; do
      [ "$n" = 0 ] && { echo "Cancelled."; return; }
      if [[ "$n" =~ ^[0-9]{1,5}$ ]] && ((10#$n >= 1 && 10#$n <= ${#files[@]})); then picked+=("${files[$((10#$n - 1))]}")
      else echo "Not in the list: $n"; return; fi
    done
  fi
  need_identity || return

  index="$(git rev-parse --git-path index)"
  saved="$(mktemp)" && cp "$index" "$saved" || return      # put back if the commit does not happen
  git reset -q
  if ! git_paths add -A -- "${picked[@]}"; then cp "$saved" "$index"; rm -f "$saved"; fail "git add failed"; return; fi
  while IFS= read -r -d '' f; do
    why="$(why_blocked "" "$f")"
    [ -n "$why" ] || continue
    echo "NOT COMMITTED: $f ($why). The file stays on this machine."
    git_paths reset -q -- "$f"
  done < <(git diff --cached --name-only --no-renames --diff-filter=d -z)
  if git diff --cached --quiet; then cp "$saved" "$index"; rm -f "$saved"; echo "Nothing left to commit."; return; fi

  branch="$(branch_name)"
  echo; git_plain diff --cached --stat
  echo; ask "Commit message (empty: cancel)"
  if [ -n "$ANSWER" ] && printf '%s' "$ANSWER" | grep -E "$SECRETS" >/dev/null; then echo "The message contains an access token."; ANSWER=""; fi
  local message="$ANSWER"
  if [ -n "$message" ] && confirm "Commit on the branch $branch? (nothing is sent to GitHub)"; then
    if git commit -q -m "$message"; then echo "Committed: $(git log -1 --format='%h %s')"; rm -f "$saved"; return; fi
    fail "the commit failed"
  fi
  cp "$saved" "$index"; rm -f "$saved"
  echo "Cancelled: nothing was committed."
}

git_push() {
  need_branch && fetch_github || return
  local branch count commit f why bad=0
  branch="$(branch_name)"
  if on_github "$branch" && ! git merge-base --is-ancestor "origin/$branch" HEAD; then
    echo "GitHub has commits that you do not have: use 'Pull latest changes' first. (This menu never force-pushes.)"
    return
  fi
  if on_github "$branch"; then count="$(git rev-list --count "origin/$branch..HEAD")"; else count=new; fi
  [ "$count" != 0 ] || { echo "Nothing to push: $branch is identical on GitHub."; return; }

  echo; echo "Commits to send:"
  git_plain log --oneline HEAD --not --remotes=origin
  while read -r commit; do                         # every commit: a file deleted later would still be public
    while IFS= read -r -d '' f; do
      why="$(why_blocked "$commit" "$f")"
      [ -n "$why" ] && { echo "BLOCKED: $f in ${commit:0:7} ($why)"; bad=1; }
    done < <(git diff-tree -r -c --root --no-commit-id --name-only --no-renames --diff-filter=d -z "$commit")
  done < <(git rev-list HEAD --not --remotes=origin)
  if [ "$bad" = 1 ]; then
    echo "Nothing was pushed. These files must be removed from the commits themselves, not only from the folder."
    echo "If a token was committed, also revoke it: it is no longer secret."
    return 1
  fi
  has_changes && echo "Note: the modifications that are not committed are not sent."
  [ "$count" = new ] && echo "The branch $branch will be created on GitHub."
  [ "$branch" = main ] && echo "Note: 'bash train.sh' installs the main branch on every machine, so this is used by the next runs."
  confirm "Push $branch to $(remote_url)?" || { echo "Cancelled."; return; }
  git push -u origin "refs/heads/$branch:refs/heads/$branch" || fail "GitHub refused the push. It asks for a GitHub token, not your password."
}

git_history() { git_plain log --graph --date=short --format='%h %ad %an: %s%d' -n 25; }

leave_branch() {                 # before a branch change: what to do with the modifications
  has_changes || return 0
  echo "You have modifications that are not committed:"; git_plain status --short
  printf '\n1. Put them aside (git stash)\n2. Keep them in the folder (git refuses if they conflict with the other branch)\n0. Cancel\n\n'
  choose 0 2 0
  case "$ANSWER" in 1) stash_changes ;; 2) return 0 ;; *) echo "Cancelled."; return 1 ;; esac
}

git_switch() {
  need_idle || return
  local branches=() i current target
  current="$(branch_name)"
  mapfile -t branches < <({ git for-each-ref --format='%(refname:lstrip=2)' refs/heads
                            git for-each-ref --format='%(refname:lstrip=3)' refs/remotes/origin; } | grep -vx HEAD | awk '!seen[$0]++')
  for i in "${!branches[@]}"; do
    printf '%3d. %s%s\n' $((i + 1)) "${branches[$i]}" "$([ "${branches[$i]}" = "$current" ] && echo "   <- current")"
  done
  printf '  0. Back\n\n'
  choose 0 "${#branches[@]}" 0
  [ "$ANSWER" != 0 ] || return
  target="${branches[$((ANSWER - 1))]}"
  [ "$target" != "$current" ] || { echo "Already on $target."; return; }
  git cat-file -e "$target:menu.sh" 2>/dev/null || git cat-file -e "origin/$target:menu.sh" 2>/dev/null \
    || echo "Note: this branch has no menu.sh, so the menu will close after the change."
  confirm "Switch from ${current:-a detached commit} to $target?" || { echo "Cancelled."; return; }
  leave_branch || return
  if git show-ref -q --verify "refs/heads/$target"; then git switch -q "$target"
  else git switch -q -c "$target" --track "origin/$target"; fi || { fail "git refused the change: nothing was modified."; return; }
  echo "Now on $target."
  restart_menu
}

git_new_branch() {
  local name
  ask "Name of the new branch (empty: cancel)"; name="$ANSWER"
  [ -n "$name" ] || return
  git check-ref-format --branch "$name" >/dev/null 2>&1 || { echo "Not a valid branch name."; return; }
  if git show-ref -q --verify "refs/heads/$name" || on_github "$name"; then echo "This branch already exists: use 'Switch branch'."; return; fi
  echo "It starts from the current state of $(branch_name | grep . || echo HEAD); your modifications stay in the folder."
  confirm "Create $name and switch to it?" || { echo "Cancelled."; return; }
  git switch -q -c "$name" && echo "Now on $name. It is only on this machine until you push it."
}

git_remote_status() {
  fetch_github || return
  local branch ahead behind
  branch="$(branch_name)"
  echo "Repository: $(remote_url)"
  if [ -z "$branch" ]; then echo "Branch: none (detached HEAD)"
  elif ! on_github "$branch"; then echo "Branch: $branch, not on GitHub yet"
  else
    read -r ahead behind < <(git rev-list --left-right --count "HEAD...origin/$branch")
    echo "Branch: $branch, $ahead commit(s) to push, $behind commit(s) to pull"
  fi
  echo; echo "Branches on GitHub:"
  git_plain for-each-ref --sort=-committerdate --format='  %(refname:lstrip=3)  %(committerdate:short)  %(subject)' refs/remotes/origin | grep -v '^  HEAD '
}

git_unstash() {
  local list=() i ref
  mapfile -t list < <(git stash list --format='%gd  %s')
  [ "${#list[@]}" -gt 0 ] || { echo "Nothing was put aside."; return; }
  for i in "${!list[@]}"; do printf '%3d. %s\n' $((i + 1)) "${list[$i]}"; done
  printf '  0. Back\n\n'
  choose 0 "${#list[@]}" 0
  [ "$ANSWER" != 0 ] || return
  ref="stash@{$((ANSWER - 1))}"
  git_plain stash show --include-untracked --stat "$ref"
  if has_changes; then echo "Commit or put aside the current modifications first."; return; fi
  confirm "Take these changes back into the folder?" || { echo "Cancelled."; return; }
  if git stash apply -q "$ref"; then
    echo "Done."
    if confirm "Remove them from the stash list, now that they are in the folder?"; then git stash drop -q "$ref"; fi
  else
    fail "some files changed in the meantime. Look for the <<<<<<< marks in the files listed as UU by 'Git status'; the stash is kept."
  fi
}

github_menu() {
  need_git || { pause; return; }
  while true; do
    clear_screen
    echo "Branch: $(branch_name | grep . || echo "none (detached HEAD)")"
    menu "GITHUB REPOSITORY" \
      "Git status" \
      "Pull latest changes" \
      "View local modifications" \
      "Create a backup" \
      "Commit local changes" \
      "Push changes to GitHub" \
      "Commit history" \
      "Switch branch" \
      "Create a new branch" \
      "Remote repository status" \
      "Take back changes put aside (stash)"
    case "$ANSWER" in
      0) return ;;
      1) git_status ;;
      2) git_pull; [ "$UPDATED" = 1 ] && restart_menu ;;
      3) git_changes ;;
      4) git_backup ;;
      5) git_commit ;;
      6) git_push ;;
      7) git_history ;;
      8) git_switch ;;
      9) git_new_branch ;;
      10) git_remote_status ;;
      11) git_unstash ;;
    esac
    pause
  done
}

update_project() {
  title "UPDATE PROJECT"
  need_git || return
  echo "Models, scores, prepared data, settings and tokens are not touched."
  git_pull
  [ "$UPDATED" = 1 ] || return
  if [ -n "$PY" ] && confirm "Also update the Python packages (requirements.txt)?"; then
    "$PY" -m pip install -q -r requirements.txt || fail "the packages were not updated; the code is."
  fi
  restart_menu
}
