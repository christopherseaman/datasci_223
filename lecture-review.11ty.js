const { readFileSync } = require("node:fs");
const { lectures } = require("./_data/nav");
const markdown = require("markdown-it")({ html: true });

// Keep line references tied to the lecture snapshot, even as the course changes.
const source = "https://github.com/christopherseaman/datasci_223/blob/dc54a61c4da77203e325a093779200d6caea122d/refs/lecture_review/";
markdown.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
  const token = tokens[index];
  const href = token.attrGet("href");
  const lecture = href.match(/^\.\.\/\.\.\/(\d{2})\/lecture_\1\.md$/);
  const review = href.match(/^(README|\d{2})\.md(#.*)?$/);
  if (review) {
    const folder = review[1] === "README" ? "" : `${review[1]}/`;
    token.attrSet("href", env.root + folder + (review[2] || ""));
  } else if (lecture) {
    token.attrSet("href", `${env.root}../${lecture[1]}/`);
  } else if (href.startsWith("../")) {
    const url = new URL(href, source);
    if (url.pathname.endsWith(".md") && url.hash.startsWith("#L")) url.search = "plain=1";
    token.attrSet("href", url.href);
  }
  return renderer.renderToken(tokens, index, options);
};

const image = markdown.renderer.rules.image;
markdown.renderer.rules.image = (tokens, index, options, env, renderer) => {
  const token = tokens[index];
  const src = token.attrGet("src");
  if (src.startsWith("media/")) token.attrSet("src", env.root + src);
  token.attrSet("loading", "lazy");
  return image(tokens, index, options, env, renderer);
};

// Match the Markdown fragment links on GitHub and on Pages.
markdown.renderer.rules.heading_open = (tokens, index, options, env, renderer) => {
  if (["h2", "h3"].includes(tokens[index].tag)) {
    tokens[index].attrSet("id", tokens[index + 1].content.toLowerCase().replace(/[^\w -]/g, "").replaceAll(" ", "-"));
  }
  return renderer.renderToken(tokens, index, options);
};

module.exports = class {
  data() {
    return {
      reviews: [{ id: "", label: "DataSci 223" }, ...lectures],
      pagination: { data: "reviews", size: 1, alias: "review" },
      eleventyComputed: {
        title: ({ review }) => `${review.label} lecture review`,
        permalink: ({ review }) => `/lecture-review/${review.id ? review.id + "/" : ""}index.html`,
      },
      eleventyExcludeFromCollections: true,
    };
  }

  render({ review }) {
    const text = readFileSync(`refs/lecture_review/${review.id || "README"}.md`, "utf8");
    const body = markdown.render(text, { root: review.id ? "../" : "./" });
    return `<style>
      .review { overflow-wrap: anywhere; }
      .review :target { scroll-margin-top: 4rem; }
      .review :is(h2, h3):target { color: #00ffcc; }
      .review h2 { margin-top: 1.5em; }
      .review h3 { margin-bottom: 0.5rem; }
      .review blockquote img { display: block; background: white; padding: 8px; }
      .review blockquote p:first-child { margin-top: 0; }
      .review blockquote p:last-child { margin-bottom: 0; }
      .review table { display: block; overflow-x: auto; }
      .review td { min-width: 7rem; vertical-align: top; }
      .review td:first-child { font-weight: 600; }
      .review.index > table:first-of-type td:first-child { min-width: 10.5rem; }
      .review.index > table:first-of-type td:first-child a:not(:first-of-type) { font-size: 0.9em; font-weight: 400; }
      @media (max-width: 768px) {
        body:not(.nav-hidden) .sidebar { display: none; }
        body.nav-hidden .sidebar { transform: none; }
        .main-content { margin-left: 0; padding-top: 3rem; }
        .review h1 { font-size: 1.8em; }
        .review h2 { font-size: 1.45em; }
        .review.index > table:first-of-type thead { position: absolute; clip-path: inset(50%); width: 1px; overflow: hidden; }
        .review.index > table:first-of-type :is(tbody, tr, td) { display: block; }
        .review.index > table:first-of-type td { border: none; padding: 4px 8px; }
        .review.index > table:first-of-type td:nth-child(2)::before { content: "Keep "; }
        .review.index > table:first-of-type td:nth-child(n+4) { display: inline-block; min-width: 0; color: #b6bdc5; }
        .review.index > table:first-of-type td:nth-child(4)::after { content: " prose words"; }
        .review.index > table:first-of-type td:nth-child(5)::after { content: " fenced lines"; }
      }
    </style>
    <article class="review${review.id ? "" : " index"}">${body}</article>`;
  }
};
