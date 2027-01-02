import { ICONS, type IconName } from "../core/icons";

export const Icon = ({ name }: { name: IconName }) => <span className="ico" dangerouslySetInnerHTML={{ __html: ICONS[name] }} />;
