(() => {
  const key = "lt_theme", root = document.documentElement;
  const meta = document.querySelector('meta[name="theme-color"]');
  let button;

  function applyTheme(theme) {
    const light = theme === "light";
    root.dataset.theme = light ? "light" : "dark";
    meta.content = light ? "#f6f7fa" : "#0f0f0f";
    if (button) {
      button.setAttribute("aria-pressed", String(light));
      button.title = light ? "Activar tema oscuro" : "Activar tema claro";
    }
  }

  applyTheme(localStorage.getItem(key));
  window.addEventListener("storage", event => {
    if (event.storageArea === localStorage && (event.key === key || event.key === null)) {
      applyTheme(event.newValue);
    }
  });
  document.addEventListener("DOMContentLoaded", () => {
    button = document.querySelector("#themeBtn");
    applyTheme(root.dataset.theme);
    button.addEventListener("click", () => {
      const theme = root.dataset.theme === "light" ? "dark" : "light";
      localStorage.setItem(key, theme);
      applyTheme(theme);
    });
  });
})();
