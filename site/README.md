# Product page

This directory is the public static GitHub Pages surface. It does not change
the Python library, research methods, release workflow or package version.

Build from the repository root:

```sh
python3 site/build.py --output /tmp/coactivity-site
python3 -m http.server 8765 --directory /tmp/coactivity-site
```

Open http://localhost:8765. The build reads the version from pyproject.toml.
CONTENT_DATE describes an actual content edit, not the build date. The visible
date and structured metadata use the same value. This follows the studio SEO
convention of explicit content dates, consistent canonical metadata and local
public-safe build inputs. Coactivity has no existing shared site passport.

The neutral tokens and plain spine layout follow the studio's approved public
visual system. Only public-facing colour values and typography roles are used;
no private design source or policy files are copied here. Fonts use installed
system fallbacks. There is no runtime dependency or analytics.

The Pages workflow builds pull requests for review. Only main can deploy.
The uploaded artifact contains generated page files only, never the checkout.
GitHub Pages must use the Actions build type; no custom domain is needed.
A project-scoped robots.txt would not control the origin, so this page has
canonical metadata and a project sitemap instead.

Before merging, require independent review on the exact head and normal
repository CI. Check narrow/wide views, light/dark modes, keyboard, links and
the installed-release example. A build does not prove publication.

Rollback uses a reviewed revert followed by the Pages workflow. For initial
publication there is no previous site artifact: immediate withdrawal is the
owner's GitHub Pages unpublish action. No package or tag is affected.

Evidence anchors: README.md (offline workflow and install), pyproject.toml
(version and Python requirement), docs/event-walkthrough.md (six events,
three incidents and p=0.25), docs/pair-forecast.md (default and opt-in methods).
Recheck these sources when updating public copy.
