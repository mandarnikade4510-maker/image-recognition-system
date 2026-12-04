const drop = document.getElementById("drop"), file = document.getElementById("file"),
  preview = document.getElementById("preview"), hint = document.getElementById("hint"),
  status = document.getElementById("status"), list = document.getElementById("results"),
  meta = document.getElementById("meta");

drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } });
["dragenter", "dragover"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => { if (e.dataTransfer.files[0]) send(e.dataTransfer.files[0]); });
file.addEventListener("change", () => { if (file.files[0]) send(file.files[0]); });

function setStatus(text, isErr) { status.textContent = text; status.classList.toggle("err", !!isErr); }

async function send(f) {
  preview.src = URL.createObjectURL(f);
  preview.hidden = false; hint.hidden = true;
  list.innerHTML = ""; meta.textContent = "";
  setStatus("Analysing image…");
  const body = new FormData(); body.append("image", f);
  try {
    const res = await fetch("/predict", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) return setStatus(data.error || "Something went wrong. Try another image.", true);
    setStatus("Top matches");
    data.results.forEach(r => {
      const pct = (r.confidence * 100).toFixed(1);
      const li = document.createElement("li");
      li.innerHTML = `<div class="row"><span></span><span class="pct">${pct}%</span></div>
        <div class="track"><div class="fill"></div></div>`;
      li.querySelector("span").textContent = r.label;
      list.appendChild(li);
      requestAnimationFrame(() => li.querySelector(".fill").style.width = pct + "%");
    });
    meta.textContent = `Predicted in ${data.ms} ms`;
  } catch {
    setStatus("Could not reach the server. Check that app.py is running.", true);
  }
}
