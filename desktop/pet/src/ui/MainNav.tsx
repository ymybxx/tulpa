import { useEffect, useState } from "preact/hooks";
import { useLocale } from "../i18n/preact";
import { t } from "../i18n";
import type { AppUpdateStatus } from "../shared/contracts";
import { Icon, type IconName } from "./icons";
import { openLook } from "./remembered";

export type MainNavPage = "chat" | "character" | "look" | "settings";

const PAGES: ReadonlyArray<{ id: MainNavPage; label: string; icon: IconName }> = [
  { id: "chat", label: "聊天", icon: "chat" },
  { id: "character", label: "角色", icon: "person" },
  { id: "look", label: "形象", icon: "face" },
  { id: "settings", label: "设置", icon: "gear" },
];

/** The main window's top navigation, drawn on the sky, plus a clear pill whenever an update awaits. */
export function MainNav({ current }: { current: MainNavPage }) {
  useLocale();
  const [update, setUpdate] = useState<AppUpdateStatus | null>(null);
  useEffect(() => {
    const api = window.desktopPet;
    if (!api?.getUpdateStatus) return;
    void api.getUpdateStatus().then(setUpdate).catch(() => undefined);
    return api.onUpdateStatus?.(setUpdate);
  }, []);
  const activeUpdate = update && (update.state === "available" || update.state === "downloading" || update.state === "ready")
    ? update : null;
  const updateText = !activeUpdate ? ""
    : activeUpdate.state === "ready" ? t("新版本 {{version}} 已就绪", { version: activeUpdate.version ?? "" })
      : activeUpdate.state === "downloading" && activeUpdate.preparing
        ? t("正在准备安装 {{version}}", { version: activeUpdate.version ?? "" })
      : activeUpdate.state === "downloading"
        ? t("正在下载 {{version}} · {{percent}}%", { version: activeUpdate.version ?? "", percent: activeUpdate.percent ?? 0 })
        : t("发现新版本 {{version}}", { version: activeUpdate.version ?? "" });

  return (
    <nav class="sn-nav" aria-label={t("主导航")}>
      {PAGES.map((page) => (
        <a href="#" aria-current={page.id === current ? "page" : undefined}
          onClick={(event) => { event.preventDefault(); if (page.id !== current) page.id === "look" ? openLook() : window.desktopPet.showMainView(page.id); }}>
          <span><Icon name={page.icon} size={14} weight={2.2} /></span>
          {t(page.label)}
          {page.id === "settings" && activeUpdate && <i class="sn-nav__dot" aria-hidden="true" />}
        </a>
      ))}
      {activeUpdate && (
        <button type="button" class={`sn-nav__update sn-nav__update--${activeUpdate.state}`}
          onClick={() => window.desktopPet.openSettings("general")}>
          <span><Icon name={activeUpdate.state === "ready" ? "check" : "spark"} size={13} weight={2.6} /></span>
          {updateText}
        </button>
      )}
    </nav>
  );
}
