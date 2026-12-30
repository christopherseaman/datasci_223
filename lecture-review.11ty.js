const { readFileSync } = require("node:fs");
const markdown = require("markdown-it")();

// Keep line references tied to the lecture snapshot, even as the course changes.
const source = "https://github.com/christopherseaman/datasci_223/blob/dc54a61c4da77203e325a093779200d6caea122d/refs/lecture_review/";
markdown.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
  const token = tokens[index];
  const href = token.attrGet("href");
  const review = href.match(/^(\d{2})\.md$/);
  if (review) {
    token.attrSet("href", `#lecture-${review[1]}`);
  } else if (href.startsWith("../")) {
    const url = new URL(href, source);
    if (url.pathname.endsWith(".md") && url.hash.startsWith("#L")) url.search = "plain=1";
    token.attrSet("href", url.href);
  }
  return renderer.renderToken(tokens, index, options);
};

function reviewText(name) {
  return readFileSync(`refs/lecture_review/${name}.md`, "utf8");
}

// Match the overview's Markdown fragment links on GitHub and on Pages.
markdown.renderer.rules.heading_open = (tokens, index, options, env, renderer) => {
  if (env.overview && tokens[index].tag === "h2") {
    tokens[index].attrSet("id", tokens[index + 1].content.toLowerCase().replaceAll(" ", "-"));
  }
  return renderer.renderToken(tokens, index, options);
};

module.exports = class {
  data() {
    return { title: "DataSci 223 lecture review", eleventyExcludeFromCollections: true };
  }

  render({ nav }) {
    const sections = nav.lectures.map(({ id }) => {
      const text = reviewText(id).replace(/^#/gm, "##");
      return `<section id="lecture-${id}">
        ${markdown.render(text)}
        <p><a href="../${id}/">Open lecture ${id}</a> · <a href="#overview">Back to overview</a></p>
      </section>`;
    });
    return `<style>
      .review { overflow-wrap: anywhere; }
      .review section { margin-top: 3rem; border-top: 2px solid #00ffcc; }
      .review :target { scroll-margin-top: 4rem; }
      .review section h2 { margin-top: 1rem; }
      .review section:target h2, .review h2:target { color: #00ffcc; }
      .review table { display: block; overflow-x: auto; }
      .review td { min-width: 7rem; vertical-align: top; }
      .review td:first-child { font-weight: 600; }
      @media (max-width: 768px) {
        body:not(.nav-hidden) .sidebar { display: none; }
        body.nav-hidden .sidebar { transform: none; }
        .main-content { margin-left: 0; padding-top: 3rem; }
        .review > table:first-of-type thead { position: absolute; clip-path: inset(50%); width: 1px; overflow: hidden; }
        .review > table:first-of-type :is(tbody, tr, td) { display: block; }
        .review > table:first-of-type td { border: none; padding: 4px 8px; }
        .review > table:first-of-type td:nth-child(2)::before { content: "Keep "; }
        .review > table:first-of-type td:nth-child(n+4) { display: inline-block; min-width: 0; color: #b6bdc5; }
        .review > table:first-of-type td:nth-child(4)::after { content: " prose words"; }
        .review > table:first-of-type td:nth-child(5)::after { content: " fenced lines"; }
      }
    </style>
    <article class="review" id="overview">
      ${markdown.render(reviewText("README"), { overview: true })}
      ${sections.join("\n")}
    </article>`;
  }
};
