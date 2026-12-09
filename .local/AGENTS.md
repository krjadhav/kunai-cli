# Development
Use trunk-based development: commit directly to main, with no feature branch, PR, or review queue by default. Commit and push completed work to origin (git push origin main); this is standing authorization.
Keep commits small, atomic, bisectable, and revertable. Split independent changes and use focused messages. Run relevant checks after each small change for fast feedback.
If main breaks, fix it immediately or revert immediately if a safe fix is not ready, verify the recovery, and push it.
When a branch is justified, keep it short-lived (hours, not days), fast-forward it into main, and delete it locally and remotely if pushed.
Check status and fetch before integrating remote work. Preserve unrelated user edits; never force-push shared history or commit secrets.
Do not update README.md and AGENT.md unless explicitly asked. By default write context to .local/. Delete unecessary context once the problem has been resolved to avoid context pollution. When it's ready to be deleted, request permission to delete.
Do not reference source material.

# Versioning
Use MAJOR.MINOR.PATCH: breaking changes, compatible features, and compatible fixes respectively. Keep package.json and package-lock.json synchronized with npm version <version> --no-git-tag-version. Documentation-only changes may retain the current version; recovery must not silently downgrade it.
Start every commit subject, including docs and reverts, with vMAJOR.MINOR.PATCH, followed by the skill's conventional type, optional scope, and summary. Example: v0.2.1 fix(viewer): handle empty results. This overrides the git-commit skill's type-first format; keep the subject within 72 characters.
Read the version from package.json and display it at the top right on every deployed screen, including loading/error states and narrow viewports. Verify the displayed version; do not equate a push with a verified deployment.
Do NOT add any attribution such, footer or signature of agent. It should only have main author commits.
DO NOT add "Coauthered-by", "Generated-by", "Assisted-by" anywhere.

# Local tools and skills
Read the relevant local instructions and use local commands first; routine use does not require web searches or update checks. If missing, install with the listed commands before proceeding. Upstream links are references for installation, troubleshooting, and intentional updates. Review updates, refresh local instructions, and run relevant checks; do not upgrade on every task.

## Web development rules (if applicable)
Before development make sure to look at the modern web guidance.
To install Modern Web Guidance, run this command from your project directory:
npx modern-web-guidance@latest install
Or if you already installed an earlier version, you can update to 1.0 by running:
npx modern-web-guidance@latest update

# Writing rules
When writing README. Please use this skill available in ~/.agents/skills/refactoring-english/

Versioning: Git commits
Upstream skill · Local skill

Read .agents/skills/git-commit/SKILL.md before committing; follow its diff review, focused staging, and safety checks. Apply this repository's version-first subject and direct-to-main commit/push rules.

If missing: npx skills add https://github.com/github/awesome-copilot --skill git-commit --yes.

Install programming language specific skills and best practices before starting the project.
