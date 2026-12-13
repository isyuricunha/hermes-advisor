# Hermes Advisor

An independent reviewer for Hermes Agent, inspired by the public [Anthropic advisor-tool pattern](https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool). This is a client-side Hermes plugin, not Anthropic's hosted advisor tool. It consults a separately configured model at decision points and returns concise guidance. It does not delegate execution.

## Purpose and use cases

Give the working agent a separate perspective at important decision points. The advisor returns concise guidance from a configured reviewer model; the primary agent retains responsibility for the decision and implementation.

Typical use cases:

- Compare competing architectural designs before committing to a migration.
- Ask for a second opinion on a difficult diagnosis, security concern, or implementation plan.
- Review a risky decision using a separately authorized model and bounded conversation context.

## Install

    hermes plugins install isyuricunha/hermes-advisor --enable

Requires Hermes Agent 1.0.0 or a compatible later 1.x release with native plugin LLM access, auxiliary-task registration, hooks, system-prompt sections and bundled skills. The plugin is disabled for review calls by default until explicitly enabled. Configure an authorized auxiliary model and review its data policy:

    auxiliary:
      advisor_review:
        provider: auto
        model: ""
        timeout: 240
    plugins:
      entries:
        advisor:
          settings:
            enabled: false

Replace the route with a configured reviewer model; auto is only the native default and does not establish model quality, entitlement or price. Enable the advisor toolset in the intended session using Hermes' native toolset configuration. Use /advisor on only after authorizing session egress. /advisor off stops future consultations; /advisor status shows configuration and counters, and /advisor last shows the most recent locally stored redacted advice.

## Usage

Call advisor with an optional focused question. Consult before substantial decisions, when an approach stalls, and before declaring complex work complete. Advice is not permission to take action. The bundled skill advisor:consulting-advisor is available through skill_view.

The plugin sends a bounded transcript, system prompt, tool names and question to the selected reviewer. Native egress redaction is mandatory; unavailable redaction prevents the call. This is not a guarantee against all private data disclosure. Do not enable this plugin for sessions whose contents may not leave the host. Advice and usage metadata are stored in profile-local plugin state; raw questions and session IDs are not retained in recent statistics. Defaults limit calls to 3 per turn and 12 per session. In-memory turn/session limits reset on process reload and are not a billing cap. Configurable settings include max_calls_per_turn, max_calls_per_session, transcript_chars, max_tokens and timeout_seconds.

The integration uses version-sensitive Hermes transcript accessors, with captured hooks as a fallback. Review the returned evidence, do not assume the reviewer is stronger, and configure pricing and quotas independently. No model calls are made by the offline tests.

## License

AGPL-3.0-only.

## Local preferences

Under `plugins.entries.advisor.settings`, use `route` for a profile-specific auxiliary slot and toolset such as `project_advisor`. Use a lowercase identifier ending in `_advisor` and keep the toolset enabled on the desired platforms. The default is `advisor_review`. Use `report_guidance` to customize the final line of the reporting instructions. Redaction and call limits still apply. Reload plugins after editing these settings.

## Release automation

After the test jobs pass on `main`, the workflow runs `@semantic-release/core` with locked dependencies under `release/`. Conventional Commits determine the next stable version. A release updates the version stamps and changelog, then verifies the Git tag and GitHub release. CI and documentation changes alone do not require a version bump.

Run `node --test release/manifest.test.mjs` from the checkout root with Node.js 26 to check version handling without publishing. After a release, fast-forward a clean development checkout with `git pull --ff-only`. Update the installed plugin separately with `hermes plugins update advisor`.

If publication stops after a version commit, compare the tested commit, changelog, tag, Git notes and GitHub release before retrying. Restore only missing artifacts from the verified release commit. Never move a published tag.
